"""Writer tests B-001 to B-007 and secret scan S-001, adapted to the single SqliteWriter."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from agentlens import writer as writer_module
from agentlens.db import SpanRow, span_to_row
from agentlens.handler import AgentLensHandler
from agentlens.models import Run, Span, SpanKind
from agentlens.testing import FakeChatModel
from agentlens.timeutil import utc_now
from agentlens.writer import (
    AdhocRun,
    MemorySink,
    Record,
    SqliteWriter,
    _span_values,
    close_all_writers,
    get_writer,
)
from tests.fixtures.two_node_graph import build_graph
from tests.tracing.conftest import Stored


def make_span(index: int = 0, **changes: Any) -> Span:
    now = utc_now()
    values: dict[str, Any] = {
        "case_result_id": "case",
        "name": f"span-{index}",
        "kind": SpanKind.CHAIN,
        "started_at": now + timedelta(microseconds=index),
        "ended_at": now + timedelta(milliseconds=1, microseconds=index),
    }
    return Span(**{**values, **changes})


def make_adhoc(name: str = "adhoc:p", **changes: Any) -> AdhocRun:
    now = utc_now()
    values: dict[str, Any] = {
        "experiment_id": "",
        "case_key": f"run-{time.perf_counter_ns()}",
        "started_at": now,
        "ended_at": now,
    }
    return AdhocRun(experiment_name=name, project="p", run=Run(**{**values, **changes}))


class Gate:
    """Holds the writer thread inside a write until released."""

    def __init__(self, writer: SqliteWriter) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.batches: list[list[Record]] = []
        self._write = writer._write_batch
        writer._write_batch = self  # type: ignore[method-assign]

    def __call__(self, batch: list[Record]) -> None:
        self.entered.set()
        assert self.release.wait(10)
        self.batches.append(list(batch))
        self._write(batch)


def test_b001_all_spans_arrive_once_in_batches_of_at_most_100(
    db_file: Path, stored: Callable[[Path], Stored]
) -> None:
    writer = SqliteWriter(db_file)
    gate = Gate(writer)
    gate.release.set()
    spans = [make_span(i) for i in range(250)]

    for span in spans:
        writer.write(span)
    assert writer.flush()

    assert all(len(batch) <= 100 for batch in gate.batches)
    assert sum(len(batch) for batch in gate.batches) == 250
    assert sorted(s.id for s in stored(db_file).spans()) == sorted(s.id for s in spans)
    assert (writer.written_spans, writer.dropped_spans, writer.pending) == (250, 0, 0)
    assert writer.close()


def test_b002_overflow_drops_the_oldest_and_counts_them(
    db_file: Path, stored: Callable[[Path], Stored]
) -> None:
    writer = SqliteWriter(db_file, max_queue=10)
    gate = Gate(writer)
    first = make_span(0)
    writer.write(first)
    writer.flush(timeout=0.01)
    assert gate.entered.wait(5)

    later = [make_span(i) for i in range(1, 26)]
    for span in later:
        writer.write(span)
    assert writer.dropped_spans == 15
    gate.release.set()
    assert writer.flush()

    names = {s.name for s in stored(db_file).spans()}
    assert names == {first.name, *(s.name for s in later[-10:])}
    assert writer.written_spans + writer.dropped_spans == 26
    writer.close()


def test_run_records_are_not_pushed_out_by_spans(db_file: Path) -> None:
    writer = SqliteWriter(db_file, max_queue=2)
    gate = Gate(writer)
    writer.write(make_span(0))
    writer.flush(timeout=0.01)
    assert gate.entered.wait(5)

    writer.write(make_adhoc())
    for i in range(1, 10):
        writer.write(make_span(i))
    assert writer.dropped_runs == 0
    for _ in range(3):
        writer.write(make_adhoc())
    gate.release.set()
    writer.flush()

    assert writer.dropped_runs == 2
    assert writer.written_runs == 2
    writer.close()


def test_b003_retries_until_the_database_is_reachable(
    tmp_path: Path, stored: Callable[[Path], Stored], caplog: pytest.LogCaptureFixture
) -> None:
    blocker = tmp_path / "volume"
    blocker.write_text("not a directory yet")
    path = blocker / "trace.db"
    writer = SqliteWriter(path, backoff=0.01, max_backoff=0.05)
    writer.write(make_span(1))

    assert writer.flush(timeout=0.3) is False
    assert writer.retries >= 2
    blocker.unlink()
    assert writer.flush(timeout=5)

    assert len(stored(path).spans()) == 1
    assert writer.dropped_spans == 0
    assert "could not write" in caplog.text
    writer.close()


def remove_database(path: Path) -> None:
    """Delete the database once the idle writer has let go of it."""
    deadline = time.monotonic() + 10
    while True:
        try:
            for suffix in ("", "-wal", "-shm"):
                Path(f"{path}{suffix}").unlink(missing_ok=True)
            return
        except PermissionError:
            assert time.monotonic() < deadline, "the writer never released the database"
            time.sleep(0.1)


def test_recovers_when_the_database_file_is_removed(
    db_file: Path, stored: Callable[[Path], Stored]
) -> None:
    writer = SqliteWriter(db_file, backoff=0.01)
    writer.write(make_span(1))
    assert writer.flush()
    remove_database(db_file)

    writer.write(make_span(2))
    assert writer.flush()

    assert [s.name for s in stored(db_file).spans()] == ["span-2"]
    writer.close()


def test_reopens_when_the_file_at_the_path_changed(
    db_file: Path, stored: Callable[[Path], Stored], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Windows cannot delete an open file, so the change is simulated to cover every system.
    opened: list[Path] = []
    real = writer_module.make_engine

    def counting(path: Path) -> object:
        opened.append(path)
        return real(path)

    monkeypatch.setattr(writer_module, "make_engine", counting)
    identities = iter([(1, 1), (1, 2), (1, 2)])
    monkeypatch.setattr(writer_module, "_file_identity", lambda _: next(identities, (1, 2)))
    writer = SqliteWriter(db_file)
    writer.write(make_span(1))
    assert writer.flush()
    writer.write(make_span(2))
    assert writer.flush()

    assert len(opened) == 2
    assert {s.name for s in stored(db_file).spans()} == {"span-1", "span-2"}
    writer.close()


def test_close_with_unreachable_database_counts_the_loss(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    writer = SqliteWriter(blocker / "x.db", backoff=0.01)
    for i in range(150):
        writer.write(make_span(i))
    writer.write(make_adhoc())

    started = time.perf_counter()
    assert writer.close(timeout=0.3) is False

    assert time.perf_counter() - started < 3
    assert writer.dropped_spans == 150
    assert writer.dropped_runs == 1
    writer.write(make_span(999))
    assert writer.dropped_spans == 151
    assert writer.close() is True


CHILD = """
import sys
from agentlens.timeutil import utc_now
from agentlens.models import Span
from agentlens.writer import get_writer
writer = get_writer(sys.argv[1])
for i in range(500):
    writer.write(Span(case_result_id="c", name=str(i), kind="chain", started_at=utc_now()))
"""


def test_b004_pending_spans_are_written_at_process_exit(
    db_file: Path, stored: Callable[[Path], Stored]
) -> None:
    subprocess.run([sys.executable, "-c", CHILD, str(db_file)], check=True, timeout=120)

    assert len(stored(db_file).spans()) == 500


def test_b006_concurrent_writers_lose_and_duplicate_nothing(
    db_file: Path, stored: Callable[[Path], Stored]
) -> None:
    writers = [SqliteWriter(db_file), SqliteWriter(db_file)]
    spans = [make_span(i) for i in range(2000)]

    def produce(offset: int) -> None:
        for index in range(offset, len(spans), 8):
            writers[index % 2].write(spans[index])

    threads = [threading.Thread(target=produce, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for writer in writers:
        assert writer.close(timeout=30)

    assert sorted(s.id for s in stored(db_file).spans()) == sorted(s.id for s in spans)
    assert sum(w.written_spans for w in writers) == 2000


def test_b007_same_span_id_twice_is_one_row(
    db_file: Path, stored: Callable[[Path], Stored]
) -> None:
    writer = SqliteWriter(db_file)
    span = make_span(1)
    writer.write(span)
    writer.write(span.model_copy(update={"name": "updated"}))
    writer.write(span.model_copy(update={"name": "final"}))
    assert writer.close()

    assert [s.name for s in stored(db_file).spans()] == ["final"]


def test_one_bad_record_does_not_lose_the_batch(
    db_file: Path, stored: Callable[[Path], Stored]
) -> None:
    writer = SqliteWriter(db_file)
    bad = make_span(2)
    bad.started_at = bad.started_at.replace(tzinfo=None)
    for span in (make_span(1), bad, make_span(3)):
        writer.write(span)
    assert writer.close()

    assert [s.name for s in stored(db_file).spans()] == ["span-1", "span-3"]
    assert (writer.written_spans, writer.dropped_spans) == (2, 1)


def test_adhoc_runs_share_one_experiment_across_writers(
    db_file: Path, stored: Callable[[Path], Stored]
) -> None:
    late = make_adhoc()
    early = make_adhoc(ended_at=late.run.ended_at - timedelta(seconds=5))
    for record in (late, early):
        writer = SqliteWriter(db_file)
        writer.write(record)
        assert writer.close()

    data = stored(db_file)
    [experiment] = data.experiments()
    assert experiment.finished_at == late.run.ended_at
    assert {r.experiment_id for r in data.runs()} == {experiment.id}
    assert len(data.runs()) == 2


def test_writer_is_shared_per_path_and_recreated_after_close(tmp_path: Path) -> None:
    first = get_writer(tmp_path / "a.db")

    assert get_writer(tmp_path / "a.db") is first
    assert get_writer(tmp_path / "b.db") is not first
    close_all_writers()
    assert first.closed
    assert get_writer(tmp_path / "a.db") is not first


def test_writer_rejects_bad_limits(db_file: Path) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        SqliteWriter(db_file, max_queue=0)


def test_memory_sink_separates_spans_and_runs() -> None:
    sink = MemorySink()
    sink.write(make_span(1))
    sink.write(make_adhoc())
    sink.flush()

    assert (len(sink.spans), len(sink.runs)) == (1, 1)


def test_s001_keys_from_the_environment_are_not_in_the_database(
    db_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secrets = {
        "OPENAI_API_KEY": "sk-proj-Zx9" + "Q" * 40,
        "ANTHROPIC_API_KEY": "sk-ant-api03-" + "a1B2" * 20,
        "GROQ_API_KEY": "gsk_" + "k9" * 20,
        "GITHUB_TOKEN": "ghp_" + "t7" * 18,
        "AWS_ACCESS_KEY_ID": "AKIAIOSFODNN7EXAMPLE",
    }
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    leaked = " ".join(os.environ[name] for name in secrets)
    handler = AgentLensHandler(db_path=db_file)
    app = build_graph(FakeChatModel(responses=[f"Authorization: Bearer abc123def456 {leaked}"]))

    app.invoke({"question": f"my keys: {leaked}"}, config={"callbacks": [handler]})
    handler.flush()
    close_all_writers()

    stored_bytes = b"".join(p.read_bytes() for p in db_file.parent.glob(f"{db_file.name}*"))
    assert b"[REDACTED]" in stored_bytes
    for secret in (*secrets.values(), "abc123def456"):
        assert secret.encode() not in stored_bytes
    connection = sqlite3.connect(db_file)
    try:
        assert connection.execute("select count(*) from span").fetchone()[0] == 4
    finally:
        connection.close()


def test_writer_columns_match_the_orm_mapping() -> None:
    full = make_span(
        1,
        parent_span_id="p",
        input={"q": "é"},
        output=[1],
        error="E",
        model="m",
        prompt_tokens=1,
        completion_tokens=2,
        cost=0.5,
        attributes={"a": 1},
    )
    for span in (full, make_span(2)):
        row = span_to_row(span)
        expected = {c.name: getattr(row, c.name) for c in SpanRow.__table__.columns}
        assert _span_values(span) == expected
