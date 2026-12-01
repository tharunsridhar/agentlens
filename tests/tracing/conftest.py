"""Fixtures for the tracing tests."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph
from sqlalchemy import select

from agentlens.db import (
    CaseResultRow,
    ExperimentRow,
    SpanRow,
    make_engine,
    row_to_span,
    session_scope,
)
from agentlens.handler import AgentLensHandler
from agentlens.models import Span
from agentlens.writer import MemorySink, close_all_writers


@pytest.fixture(autouse=True)
def _isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("AGENTLENS_DB", str(tmp_path / "default.db"))
    yield
    close_all_writers(timeout=2)


@pytest.fixture
def sink() -> MemorySink:
    return MemorySink()


@pytest.fixture
def handler(sink: MemorySink) -> AgentLensHandler:
    return AgentLensHandler(sink=sink, case_result_id="case-1")


@pytest.fixture
def db_file(tmp_path: Path) -> Path:
    return tmp_path / "trace.db"


class Stored:
    """Reads back what a writer stored."""

    def __init__(self, path: Path) -> None:
        self.engine = make_engine(path)

    def spans(self) -> list[Span]:
        with session_scope(self.engine) as session:
            rows = session.scalars(select(SpanRow).order_by(SpanRow.started_at)).all()
            return [row_to_span(row) for row in rows]

    def runs(self) -> list[CaseResultRow]:
        with session_scope(self.engine) as session:
            return list(
                session.scalars(select(CaseResultRow).order_by(CaseResultRow.started_at)).all()
            )

    def experiments(self) -> list[ExperimentRow]:
        with session_scope(self.engine) as session:
            return list(session.scalars(select(ExperimentRow)).all())


@pytest.fixture
def stored() -> Callable[[Path], Stored]:
    return Stored


def single_node(function: Callable[..., Any], **node_options: Any) -> Any:
    """Compile a graph with one node named ``work``."""

    class State(TypedDict, total=False):
        question: str
        output: str

    graph = StateGraph(State)
    graph.add_node("work", function, **node_options)
    graph.add_edge(START, "work")
    graph.add_edge("work", END)
    return graph.compile()


def by_name(spans: list[Span], name: str) -> Span:
    """Return the only span with this name."""
    matches = [s for s in spans if s.name == name]
    assert len(matches) == 1, f"expected one span named {name!r}, got {[s.name for s in spans]}"
    return matches[0]
