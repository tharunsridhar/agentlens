"""Framework-neutral data models shared by tracing, evaluation and storage."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def new_id() -> str:
    """Return a new UUID4 string."""
    return str(uuid4())


class SpanKind(StrEnum):
    """What kind of step a span records."""

    CHAIN = "chain"
    NODE = "node"
    LLM = "llm"
    TOOL = "tool"
    RETRIEVER = "retriever"


class SpanStatus(StrEnum):
    """Outcome of a span."""

    OK = "ok"
    ERROR = "error"


class RunStatus(StrEnum):
    """Outcome of one agent run on one case."""

    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"


class ExperimentStatus(StrEnum):
    """Lifecycle of an experiment."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class Span(BaseModel):
    """One timed operation inside a run."""

    id: str = Field(default_factory=new_id)
    case_result_id: str
    parent_span_id: str | None = None
    name: str
    kind: SpanKind
    started_at: datetime
    ended_at: datetime | None = None
    status: SpanStatus = SpanStatus.OK
    input: Any = None
    output: Any = None
    error: str | None = None
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost: float | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)

    @property
    def duration_ms(self) -> float | None:
        """Elapsed milliseconds, or None while the span is still open."""
        if self.ended_at is None:
            return None
        return (self.ended_at - self.started_at).total_seconds() * 1000


class Run(BaseModel):
    """One execution of an agent on one input (stored as a ``case_result`` row)."""

    id: str = Field(default_factory=new_id)
    experiment_id: str
    case_key: str
    trial_idx: int = 0
    status: RunStatus = RunStatus.OK
    input: Any = None
    expected: dict[str, Any] | None = None
    output: Any = None
    error: str | None = None
    started_at: datetime
    ended_at: datetime
    latency_ms: int = 0
    total_tokens: int | None = None
    total_cost: float | None = None
    cost_partial: bool = False
    tags: list[str] = Field(default_factory=list)


class Case(BaseModel):
    """One test case from a dataset."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    input: Any
    expected: dict[str, Any] | None = None
    tags: list[str] = Field(default_factory=list)


class Usage(BaseModel):
    """Token and cost totals for a set of spans."""

    total_tokens: int | None
    total_cost: float | None
    cost_partial: bool


def summarize_usage(spans: list[Span]) -> Usage:
    """Add up tokens and cost over the LLM spans.

    Unknown values are never counted as zero. If any LLM span has no cost, the total is
    marked partial and holds only the known part (None when nothing is known).
    """
    llm = [s for s in spans if s.kind == SpanKind.LLM]
    if not llm:
        return Usage(total_tokens=0, total_cost=0.0, cost_partial=False)
    tokens = [
        (s.prompt_tokens or 0) + (s.completion_tokens or 0)
        for s in llm
        if s.prompt_tokens is not None or s.completion_tokens is not None
    ]
    costs = [s.cost for s in llm if s.cost is not None]
    return Usage(
        total_tokens=sum(tokens) if tokens else None,
        total_cost=sum(costs) if costs else None,
        cost_partial=len(costs) < len(llm),
    )
