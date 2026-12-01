"""Where finished spans go: a background SQLite writer, or a list in memory."""

from __future__ import annotations

import atexit
import logging
import os
import threading
import time
import weakref
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

from sqlalchemy import Connection, Engine, Table, select, update
from sqlalchemy.dialects.sqlite import Insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import OperationalError

from agentlens import __version__, config
from agentlens.db import CaseResultRow, ExperimentRow, SpanRow, make_engine, run_to_row
from agentlens.models import ExperimentStatus, Run, Span, new_id
from agentlens.serialize import dumps

logger = logging.getLogger(__name__)

DEFAULT_MAX_QUEUE = 10_000
MAX_BATCH = 100
_LINGER_SECONDS = 0.05
# Closing the last SQLite connection checkpoints the log, so it is kept open while busy.
_IDLE_RELEASE_SECONDS = 1.0
_EXIT_TIMEOUT = 5.0

_SPAN_TABLE = cast(Table, SpanRow.__table__)
_RUN_TABLE = cast(Table, CaseResultRow.__table__)
_EXPERIMENT_TABLE = cast(Table, ExperimentRow.__table__)


@dataclass(frozen=True)
class AdhocRun:
    """A run traced outside ``agentlens run``.

    The experiment is found by name, or created, when the record is written. The
    ``experiment_id`` on ``run`` is replaced with the id of that experiment.
    """

    experiment_name: str
    project: str
    run: Run


Record = Span | AdhocRun


class SpanSink(Protocol):
    """Anything that accepts finished spans and run records."""

    def write(self, item: Record) -> None:
        """Accept one record without blocking the caller for long."""

    def flush(self) -> object:
        """Return once accepted records are stored."""


class MemorySink:
    """Keeps records in lists. Used by the evaluation runner and in tests."""

    def __init__(self) -> None:
        self.spans: list[Span] = []
        self.runs: list[AdhocRun] = []

    def write(self, item: Record) -> None:
        """Append the record to the matching list."""
        if isinstance(item, Span):
            self.spans.append(item)
        else:
            self.runs.append(item)

    def flush(self) -> None:
        """Nothing to do: records are available as soon as they are written."""


def _upsert(table: Table) -> Insert:
    statement = sqlite_insert(table)
    return statement.on_conflict_do_update(
        index_elements=[table.c.id],
        set_={c.name: statement.excluded[c.name] for c in table.columns if c.name != "id"},
    )


_UPSERT_SPAN = _upsert(_SPAN_TABLE)
_UPSERT_RUN = _upsert(_RUN_TABLE)


def _values(row: object, table: Table) -> dict[str, Any]:
    return {column.name: getattr(row, column.name) for column in table.columns}


def _span_values(span: Span) -> dict[str, Any]:
    """The columns of one span. Same mapping as ``db.span_to_row`` without the ORM cost."""
    return {
        "id": span.id,
        "case_result_id": span.case_result_id,
        "parent_span_id": span.parent_span_id,
        "name": span.name,
        "kind": span.kind.value,
        "started_at": span.started_at,
        "ended_at": span.ended_at,
        "status": span.status.value,
        "input_json": None if span.input is None else dumps(span.input),
        "output_json": None if span.output is None else dumps(span.output),
        "error": span.error,
        "model": span.model,
        "prompt_tokens": span.prompt_tokens,
        "completion_tokens": span.completion_tokens,
        "cost": span.cost,
        "attributes_json": dumps(span.attributes),
    }


def _file_identity(path: Path) -> tuple[int, int] | None:
    """Which file is at ``path`` right now, or None when there is none."""
    try:
        info = os.stat(path)
    except OSError:
        return None
    return info.st_dev, info.st_ino


class SqliteWriter:
    """Writes records to SQLite from a background thread.

    ``write`` only appends to a bounded queue. When the queue is full the oldest span is
    dropped and counted in ``dropped_spans``. Spans are upserted by id, so writing the
    same span twice leaves one row. Database errors such as a locked file are retried with
    exponential backoff until they clear or the writer is closed.

    Counters:
        written_spans, written_runs: Records stored.
        dropped_spans, dropped_runs: Records lost to overflow, shutdown or bad data.
        retries: Failed write attempts that were tried again.
    """

    def __init__(
        self,
        db_path: str | os.PathLike[str] | None = None,
        *,
        max_queue: int = DEFAULT_MAX_QUEUE,
        batch_size: int = MAX_BATCH,
        backoff: float = 0.05,
        max_backoff: float = 2.0,
    ) -> None:
        if max_queue < 1 or batch_size < 1:
            raise ValueError("max_queue and batch_size must be at least 1.")
        self.path: Path = config.db_path(db_path)
        self.max_queue = max_queue
        self.batch_size = min(batch_size, MAX_BATCH)
        self._backoff = backoff
        self._max_backoff = max_backoff
        self.written_spans = 0
        self.written_runs = 0
        self.dropped_spans = 0
        self.dropped_runs = 0
        self.retries = 0
        self._spans: deque[Span] = deque()
        self._runs: deque[AdhocRun] = deque()
        self._condition = threading.Condition()
        self._in_flight = 0
        self._flush_waiters = 0
        self._closed = False
        self._stop = threading.Event()
        self._engine: Engine | None = None
        self._connection: Connection | None = None
        self._identity: tuple[int, int] | None = None
        self._thread = threading.Thread(target=self._work, name="agentlens-writer", daemon=True)
        self._thread.start()
        _LIVE.add(self)

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` has been called."""
        return self._closed

    @property
    def pending(self) -> int:
        """Records accepted but not yet stored or dropped."""
        with self._condition:
            return len(self._spans) + len(self._runs) + self._in_flight

    def write(self, item: Record) -> None:
        """Queue a record. Never blocks on the database and never raises for a full queue."""
        with self._condition:
            if self._closed:
                self._count_dropped(item)
                return
            if isinstance(item, Span):
                if len(self._spans) >= self.max_queue:
                    self._spans.popleft()
                    self.dropped_spans += 1
                self._spans.append(item)
            else:
                if len(self._runs) >= self.max_queue:
                    self._runs.popleft()
                    self.dropped_runs += 1
                self._runs.append(item)
            # Waking the thread for every record would cost more than the record itself.
            queued = len(self._spans) + len(self._runs)
            if queued == 1 or queued == self.batch_size:
                self._condition.notify_all()

    def flush(self, timeout: float = 10.0) -> bool:
        """Wait until the queue is empty.

        Returns:
            False when records are still pending after ``timeout`` seconds.
        """
        with self._condition:
            self._flush_waiters += 1
            self._condition.notify_all()
            try:
                return self._condition.wait_for(self._idle, timeout)
            finally:
                self._flush_waiters -= 1

    def close(self, timeout: float = _EXIT_TIMEOUT) -> bool:
        """Flush, then stop the thread. Records that cannot be stored in time are dropped."""
        if self._closed:
            return True
        drained = self.flush(timeout)
        with self._condition:
            self._closed = True
            self._stop.set()
            self._condition.notify_all()
        self._thread.join(timeout)
        with self._condition:
            leftover: list[Record] = [*self._runs, *self._spans]
            for item in leftover:
                self._count_dropped(item)
            self._runs.clear()
            self._spans.clear()
        if not drained:
            logger.warning(
                "AgentLens closed with unsaved records (%d spans dropped). Check %s.",
                self.dropped_spans,
                self.path,
            )
        return drained

    def _idle(self) -> bool:
        return not self._spans and not self._runs and not self._in_flight

    def _batch_ready(self) -> bool:
        return (
            len(self._spans) + len(self._runs) >= self.batch_size
            or self._flush_waiters > 0
            or self._stop.is_set()
        )

    def _next_batch(self) -> list[Record]:
        def has_work() -> bool:
            return bool(self._spans or self._runs or self._stop.is_set())

        if self._connection is not None:
            with self._condition:
                busy = self._condition.wait_for(has_work, _IDLE_RELEASE_SECONDS)
            # Released outside the lock so that closing never blocks the caller of write().
            if not busy:
                self._release()
        with self._condition:
            self._condition.wait_for(has_work)
            # Give a slow producer a moment so that records share one transaction.
            deadline = time.monotonic() + _LINGER_SECONDS
            while not self._batch_ready():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(remaining)
            if self._stop.is_set():
                return []
            batch: list[Record] = []
            while self._runs and len(batch) < self.batch_size:
                batch.append(self._runs.popleft())
            while self._spans and len(batch) < self.batch_size:
                batch.append(self._spans.popleft())
            self._in_flight = len(batch)
            return batch

    def _work(self) -> None:
        while not self._stop.is_set():
            batch = self._next_batch()
            if batch:
                self._deliver(batch)
            with self._condition:
                self._in_flight = 0
                self._condition.notify_all()
        self._release()

    def _release(self) -> None:
        """Close the database connection. Only the writer thread may call this."""
        connection, self._connection = self._connection, None
        if connection is not None:
            try:
                connection.close()
            except Exception:
                logger.debug("AgentLens could not close its connection.", exc_info=True)

    def _deliver(self, batch: list[Record]) -> None:
        delay = self._backoff
        attempt = 0
        while True:
            try:
                self._write_batch(batch)
                return
            except (OperationalError, OSError) as exc:
                # Locked, unreachable or deleted database: reopen it and try again.
                self._release()
                self._engine = None
                self.retries += 1
                log = logger.warning if attempt == 0 else logger.debug
                log("AgentLens could not write to %s, retrying: %s", self.path, exc)
                attempt += 1
                if self._stop.wait(delay):
                    with self._condition:
                        for item in batch:
                            self._count_dropped(item)
                    return
                delay = min(delay * 2, self._max_backoff)
            except Exception:
                if len(batch) > 1:
                    # One bad record must not take the rest of the batch with it.
                    for item in batch:
                        self._deliver([item])
                else:
                    logger.warning("AgentLens dropped a record it could not store.", exc_info=True)
                    with self._condition:
                        self._count_dropped(batch[0])
                return

    def _write_batch(self, batch: list[Record]) -> None:
        # Linux and macOS allow an open file to be deleted or replaced. Writes would then go
        # to the old file without any error, so reopen when the file at the path changed.
        if self._connection is not None and _file_identity(self.path) != self._identity:
            self._release()
            self._engine = None
        if self._engine is None:
            self._engine = make_engine(self.path)
        if self._connection is None:
            self._connection = self._engine.connect()
            self._identity = _file_identity(self.path)
        spans = [item for item in batch if isinstance(item, Span)]
        runs = [item for item in batch if isinstance(item, AdhocRun)]
        span_values = [_span_values(span) for span in spans]
        connection = self._connection
        with connection.begin():
            for record in runs:
                _write_run(connection, record)
            if span_values:
                connection.execute(_UPSERT_SPAN, span_values)
        self.written_spans += len(spans)
        self.written_runs += len(runs)

    def _count_dropped(self, item: Record) -> None:
        if isinstance(item, Span):
            self.dropped_spans += 1
        else:
            self.dropped_runs += 1


def _write_run(connection: Connection, record: AdhocRun) -> None:
    run = record.run
    table = _EXPERIMENT_TABLE
    connection.execute(
        sqlite_insert(table)
        .values(
            id=new_id(),
            name=record.experiment_name,
            status=ExperimentStatus.COMPLETED.value,
            dataset_name="",
            dataset_hash="",
            config_json=dumps({"adhoc": True, "project": record.project}),
            git_sha=None,
            versions_json=dumps({"agentlens": __version__}),
            started_at=run.started_at,
            finished_at=run.ended_at,
        )
        .on_conflict_do_nothing(index_elements=[table.c.name])
    )
    experiment_id, finished_at = connection.execute(
        select(table.c.id, table.c.finished_at).where(table.c.name == record.experiment_name)
    ).one()
    if finished_at is None or finished_at < run.ended_at:
        connection.execute(
            update(table).where(table.c.id == experiment_id).values(finished_at=run.ended_at)
        )
    row = run_to_row(run.model_copy(update={"experiment_id": experiment_id}))
    connection.execute(_UPSERT_RUN, _values(row, _RUN_TABLE))


_LIVE: weakref.WeakSet[SqliteWriter] = weakref.WeakSet()
_SHARED: dict[Path, SqliteWriter] = {}
_SHARED_LOCK = threading.Lock()


def get_writer(db_path: str | os.PathLike[str] | None = None) -> SqliteWriter:
    """Return the process-wide writer for a database file, creating it when needed."""
    path = config.db_path(db_path)
    with _SHARED_LOCK:
        writer = _SHARED.get(path)
        if writer is None or writer.closed:
            writer = _SHARED[path] = SqliteWriter(path)
        return writer


def close_all_writers(timeout: float = _EXIT_TIMEOUT) -> None:
    """Flush and stop every writer. Runs automatically when the process exits."""
    for writer in list(_LIVE):
        writer.close(timeout)
    with _SHARED_LOCK:
        _SHARED.clear()


atexit.register(close_all_writers)
