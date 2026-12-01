"""Shapes of aggregate and comparison results, shared by the CLI, the API and the dashboard."""

from __future__ import annotations

from pydantic import BaseModel, Field


class EvaluatorSummary(BaseModel):
    """Aggregate of one evaluator over an experiment."""

    threshold: float
    pass_rate: float | None
    mean_score: float | None
    cases_applicable: int
    cases_passed: int
    errors: int = 0
    skipped: int = 0
    pass_at_k: float | None = None
    mean_flakiness: float | None = None


class ExperimentSummary(BaseModel):
    """Aggregate of a whole experiment."""

    total_cases: int
    total_runs: int
    ok_runs: int
    error_runs: int
    timeout_runs: int
    evaluators: dict[str, EvaluatorSummary] = Field(default_factory=dict)
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    total_tokens: int | None = None
    total_cost: float | None = None
    cost_partial: bool = False
    flakiness: dict[str, dict[str, float]] = Field(default_factory=dict)


class EvaluatorComparison(BaseModel):
    """How one evaluator moved between two experiments."""

    name: str
    gated: bool
    n: int
    baseline_mean: float | None
    candidate_mean: float | None
    mean_delta: float | None
    ci_low: float | None = None
    ci_high: float | None = None
    ci_reliable: bool = False
    regressed: bool = False
    improved: bool = False


class CaseDelta(BaseModel):
    """One case that moved beyond the tolerance on one evaluator."""

    case_key: str
    evaluator: str
    baseline_score: float
    candidate_score: float
    delta: float
    baseline_run_id: str | None = None
    candidate_run_id: str | None = None


class Pair(BaseModel):
    """A baseline and candidate value side by side."""

    baseline: float | None = None
    candidate: float | None = None


class GateResult(BaseModel):
    """Whether the comparison should fail a CI job."""

    failed: bool
    reasons: list[str] = Field(default_factory=list)
    exit_code: int


class CompareReport(BaseModel):
    """Full result of comparing a candidate experiment with a baseline."""

    baseline: str
    candidate: str
    tolerance: float
    common_cases: int
    missing_in_candidate: list[str] = Field(default_factory=list)
    missing_in_baseline: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    evaluators: list[EvaluatorComparison] = Field(default_factory=list)
    regressed_cases: list[CaseDelta] = Field(default_factory=list)
    improved_cases: list[CaseDelta] = Field(default_factory=list)
    cost: Pair = Field(default_factory=Pair)
    cost_partial: bool = False
    latency_p95_ms: Pair = Field(default_factory=Pair)
    gate: GateResult
