"""Response models of the API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from agentlens.results import ExperimentSummary


class Health(BaseModel):
    status: str
    version: str


class ExperimentListItem(BaseModel):
    name: str
    status: str
    dataset_name: str
    started_at: datetime
    finished_at: datetime | None
    summary: ExperimentSummary | None


class ExperimentDetail(ExperimentListItem):
    dataset_hash: str
    config: dict[str, Any]
    git_sha: str | None
    versions: dict[str, str]


class Score(BaseModel):
    evaluator: str
    status: str
    score: float | None
    passed: bool | None


class CaseItem(BaseModel):
    id: str
    case_key: str
    trial_idx: int
    status: str
    latency_ms: int
    total_tokens: int | None
    total_cost: float | None
    cost_partial: bool
    tags: list[str]
    error: str | None
    failed: bool
    scores: list[Score]


class CasePage(BaseModel):
    total: int
    items: list[CaseItem]


class SpanNode(BaseModel):
    id: str
    parent_span_id: str | None
    name: str
    kind: str
    started_at: datetime
    ended_at: datetime | None
    duration_ms: float | None
    status: str
    input: Any
    output: Any
    error: str | None
    model: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cost: float | None
    attributes: dict[str, Any]
    children: list[SpanNode] = Field(default_factory=list)


class EvaluationItem(BaseModel):
    evaluator: str
    evaluator_version: str
    status: str
    score: float | None
    passed: bool | None
    reason: str | None
    details: Any
    judge_model: str | None
    raw_score: float | None
    created_at: datetime


class RunDetail(BaseModel):
    id: str
    experiment_name: str
    case_key: str
    trial_idx: int
    status: str
    input: Any
    expected: Any
    output: Any
    error: str | None
    started_at: datetime
    ended_at: datetime
    latency_ms: int
    total_tokens: int | None
    total_cost: float | None
    cost_partial: bool
    tags: list[str]
    spans: list[SpanNode]
    evaluations: list[EvaluationItem]
