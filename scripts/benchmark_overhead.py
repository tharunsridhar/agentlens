"""Measure tracing overhead, writer throughput, storage size and loss accounting.

Run from the repository root:

    python scripts/benchmark_overhead.py

Everything uses the fake model, so no API key or network is needed.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import random
import sqlite3
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph

from agentlens.handler import AgentLensHandler
from agentlens.models import Span, new_id
from agentlens.testing import FakeChatModel
from agentlens.writer import MemorySink, SqliteWriter


class State(TypedDict, total=False):
    question: str
    context: str
    output: str


@tool
def search_kb(query: str) -> str:
    """Return a help article."""
    return "To reset your password, open Settings and choose Reset password. " * 5


def build_agent(delay: float) -> Any:
    """Router, retrieve and answer, with one model call and one tool call."""
    model = FakeChatModel(responses=["Open Settings and choose Reset password."], delay=delay)

    def router(state: State) -> State:
        return {}

    def retrieve(state: State) -> State:
        return {"context": search_kb.invoke({"query": state["question"]})}

    def answer(state: State) -> State:
        prompt = f"{state['context']}\n\nQuestion: {state['question']}"
        return {"output": str(model.invoke(prompt).content)}

    graph = StateGraph(State)
    graph.add_node("router", router)
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer", answer)
    graph.add_edge(START, "router")
    graph.add_edge("router", "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


INPUT = {"question": "How do I reset my password?"}


def timed(app: Any, handler: AgentLensHandler | None) -> float:
    config = {"callbacks": [handler]} if handler else {}
    start = time.perf_counter()
    app.invoke(INPUT, config=config)
    return time.perf_counter() - start


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def paired_overhead(delay: float, runs: int, db: Path) -> dict[str, float]:
    """Time each run with and without the handler, alternating which goes first."""
    app = build_agent(delay)
    writer = SqliteWriter(db)
    handler = AgentLensHandler(project="bench", sink=writer)
    for _ in range(3):
        timed(app, None)
        timed(app, handler)
    plain: list[float] = []
    traced: list[float] = []
    order = random.Random(0)
    for _ in range(runs):
        if order.random() < 0.5:
            plain.append(timed(app, None))
            traced.append(timed(app, handler))
        else:
            traced.append(timed(app, handler))
            plain.append(timed(app, None))
    writer.close(timeout=60)
    ratios = [(t - p) / p * 100 for t, p in zip(traced, plain, strict=True)]
    extra = [(t - p) * 1000 for t, p in zip(traced, plain, strict=True)]
    return {
        "runs": runs,
        "plain_median_ms": statistics.median(plain) * 1000,
        "traced_median_ms": statistics.median(traced) * 1000,
        "overhead_median_pct": statistics.median(ratios),
        "overhead_p95_pct": percentile(ratios, 0.95),
        "extra_median_ms": statistics.median(extra),
        "extra_p95_ms": percentile(extra, 0.95),
    }


def capture_spans() -> list[Span]:
    sink = MemorySink()
    handler = AgentLensHandler(sink=sink, case_result_id=new_id())
    build_agent(0).invoke(INPUT, config={"callbacks": [handler]})
    return sink.spans


def copies(templates: list[Span], count: int) -> list[Span]:
    return [templates[i % len(templates)].model_copy(update={"id": new_id()}) for i in range(count)]


def count_rows(db: Path) -> int:
    connection = sqlite3.connect(db)
    try:
        return int(connection.execute("select count(*) from span").fetchone()[0])
    finally:
        connection.close()


def throughput(templates: list[Span], count: int, db: Path) -> dict[str, float]:
    """Queue large enough that nothing is dropped; time until all spans are on disk."""
    spans = copies(templates, count)
    writer = SqliteWriter(db, max_queue=count)
    start = time.perf_counter()
    for span in spans:
        writer.write(span)
    writer.flush(timeout=600)
    elapsed = time.perf_counter() - start
    writer.close()
    connection = sqlite3.connect(db)
    try:
        connection.execute("pragma wal_checkpoint(truncate)")
    finally:
        connection.close()
    stored = count_rows(db)
    return {
        "spans": count,
        "stored": stored,
        "seconds": elapsed,
        "spans_per_second": count / elapsed,
        "bytes_per_span": db.stat().st_size / stored,
    }


def load_accounting(templates: list[Span], count: int, db: Path) -> dict[str, float]:
    """Emit as fast as possible into the default queue and account for every span."""
    spans = copies(templates, count)
    writer = SqliteWriter(db)
    start = time.perf_counter()
    for span in spans:
        writer.write(span)
    emit_seconds = time.perf_counter() - start
    writer.flush(timeout=600)
    writer.close()
    return {
        "emitted": count,
        "delivered": writer.written_spans,
        "dropped": writer.dropped_spans,
        "rows": count_rows(db),
        "unaccounted": count - writer.written_spans - writer.dropped_spans,
        "emit_seconds": emit_seconds,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=60, help="paired runs with a 200 ms model")
    parser.add_argument("--fast-runs", type=int, default=400, help="paired runs with no delay")
    parser.add_argument("--spans", type=int, default=20_000, help="spans for throughput")
    parser.add_argument("--load", type=int, default=100_000, help="spans for loss accounting")
    parser.add_argument("--json", action="store_true", help="print JSON only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        templates = capture_spans()
        slow = paired_overhead(0.2, args.runs, root / "slow.db")
        fast = paired_overhead(0.0, args.fast_runs, root / "fast.db")
        fast["spans_per_run"] = len(templates)
        fast["extra_per_span_ms"] = fast["extra_median_ms"] / len(templates)
        results = {
            "machine": f"{platform.system()} {platform.release()}, "
            f"Python {platform.python_version()}",
            "overhead_200ms_model": slow,
            "overhead_zero_delay": fast,
            "writer_throughput": throughput(templates, args.spans, root / "throughput.db"),
            "load_accounting": load_accounting(templates, args.load, root / "load.db"),
        }

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for section, values in results.items():
            if isinstance(values, str):
                print(f"{section}: {values}")
                continue
            print(f"\n{section}")
            for key, value in values.items():
                print(
                    f"  {key}: {value:,.3f}" if isinstance(value, float) else f"  {key}: {value:,}"
                )

    passed = (
        results["overhead_200ms_model"]["overhead_median_pct"] < 5  # type: ignore[index]
        and results["writer_throughput"]["spans_per_second"] >= 500  # type: ignore[index]
        and results["load_accounting"]["unaccounted"] == 0  # type: ignore[index]
    )
    if not args.json:
        print(f"\ntargets met: {'yes' if passed else 'no'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
