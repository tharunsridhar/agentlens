"""Evaluator contract: every evaluator turns an ``EvalContext`` into an ``EvalResult``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from agentlens.models import Case, RunStatus, Span, SpanKind
from agentlens.serialize import dumps

DEFAULT_THRESHOLD = 0.5
RUN_FAILED_REASON = "run failed"


class EvalStatus(StrEnum):
    """Whether an evaluation produced a score."""

    OK = "ok"
    ERROR = "error"
    SKIPPED = "skipped"


class EvalContext(BaseModel):
    """Everything an evaluator may look at for one run."""

    case: Case
    output: Any = None
    spans: list[Span] = Field(default_factory=list)
    latency_ms: float = 0
    cost: float | None = None
    status: RunStatus = RunStatus.OK

    @property
    def expected(self) -> dict[str, Any]:
        """The case's expected values, or an empty dict."""
        return self.case.expected or {}

    @property
    def output_text(self) -> str:
        """The agent output as text. Non-strings are rendered as compact JSON."""
        if self.output is None:
            return ""
        return self.output if isinstance(self.output, str) else dumps(self.output)

    def spans_of(self, kind: SpanKind) -> list[Span]:
        """Spans of one kind in the order they started."""
        return sorted((s for s in self.spans if s.kind == kind), key=lambda s: s.started_at)


class EvalResult(BaseModel):
    """Score for one run. ``score`` is None unless ``status`` is ok."""

    status: EvalStatus = EvalStatus.OK
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    passed: bool | None = None
    reason: str | None = None
    details: dict[str, Any] | None = None
    judge_model: str | None = None
    raw_score: float | None = None


class Evaluator(ABC):
    """Base class for built-in and custom evaluators.

    Args:
        name: Label used in reports. Defaults to the class name. Give two instances of the
            same class different names.
        threshold: A run passes when ``score >= threshold``.
    """

    version: str = "1"
    required_field: str | None = None

    def __init__(self, *, name: str | None = None, threshold: float = DEFAULT_THRESHOLD) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1.")
        self.name = name or type(self).__name__
        self.threshold = threshold

    def applies_to(self, case: Case) -> bool:
        """Whether the case carries the expected field this evaluator needs."""
        if self.required_field is None:
            return True
        return (case.expected or {}).get(self.required_field) is not None

    def prepare(self) -> None:
        """Check configuration before any case runs. Raise ``UsageError`` if it is unusable."""
        return None

    @abstractmethod
    def evaluate(self, ctx: EvalContext) -> EvalResult:
        """Score one run."""

    def score(
        self, value: float, reason: str | None = None, details: dict[str, Any] | None = None
    ) -> EvalResult:
        """Build an ok result and apply the pass threshold."""
        value = min(1.0, max(0.0, float(value)))
        return EvalResult(
            score=value, passed=value >= self.threshold, reason=reason, details=details
        )

    def skip(self, reason: str) -> EvalResult:
        """Build a skipped result."""
        return EvalResult(status=EvalStatus.SKIPPED, reason=reason)

    def error(self, reason: str, details: dict[str, Any] | None = None) -> EvalResult:
        """Build an error result. Failures never become a score of zero."""
        return EvalResult(status=EvalStatus.ERROR, reason=reason, details=details)

    def missing_field_result(self) -> EvalResult:
        """The skipped result for a case without the field this evaluator needs."""
        return self.skip(f"case has no expected '{self.required_field}'")

    def run(self, ctx: EvalContext) -> EvalResult:
        """Apply the shared skip rules, then evaluate. Never raises."""
        if not self.applies_to(ctx.case):
            return self.missing_field_result()
        if ctx.status != RunStatus.OK:
            return self.skip(RUN_FAILED_REASON)
        try:
            return self.evaluate(ctx)
        except Exception as exc:
            return self.error(f"evaluator raised {type(exc).__name__}: {exc}")
