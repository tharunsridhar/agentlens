"""Evaluators that enforce ceilings on steps, latency and cost."""

from __future__ import annotations

from agentlens.errors import UsageError
from agentlens.evaluators.base import DEFAULT_THRESHOLD, EvalContext, EvalResult, Evaluator
from agentlens.models import SpanKind

_LATENCY_SLACK_MS = 1e-6
_COST_SLACK_USD = 1e-12


class StepBudget(Evaluator):
    """Score 1.0 when the run made at most ``max_steps`` LLM calls.

    Args:
        max_steps: Largest allowed number of LLM spans.
        name: Label used in reports.
        threshold: Pass threshold.
    """

    def __init__(
        self,
        max_steps: int,
        *,
        name: str | None = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        super().__init__(name=name, threshold=threshold)
        _require_non_negative("max_steps", max_steps)
        self.max_steps = max_steps

    def evaluate(self, ctx: EvalContext) -> EvalResult:
        """Count the LLM spans."""
        steps = len(ctx.spans_of(SpanKind.LLM))
        within = steps <= self.max_steps
        reason = f"{steps} LLM calls, limit {self.max_steps}"
        return self.score(1.0 if within else 0.0, reason, {"steps": steps})


class MaxLatency(Evaluator):
    """Score 1.0 when the run finished within ``seconds``.

    Args:
        seconds: Latency ceiling. A run exactly at the limit passes.
        name: Label used in reports.
        threshold: Pass threshold.
    """

    def __init__(
        self,
        seconds: float,
        *,
        name: str | None = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        super().__init__(name=name, threshold=threshold)
        _require_non_negative("seconds", seconds)
        self.seconds = seconds

    def evaluate(self, ctx: EvalContext) -> EvalResult:
        """Compare the run latency with the ceiling."""
        within = ctx.latency_ms <= self.seconds * 1000 + _LATENCY_SLACK_MS
        reason = f"latency {ctx.latency_ms / 1000:.3f}s, limit {self.seconds:g}s"
        return self.score(1.0 if within else 0.0, reason)


class MaxCost(Evaluator):
    """Score 1.0 when the run cost at most ``usd``. Skipped when the cost is unknown.

    Args:
        usd: Cost ceiling in US dollars. A run exactly at the limit passes.
        name: Label used in reports.
        threshold: Pass threshold.
    """

    def __init__(
        self,
        usd: float,
        *,
        name: str | None = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        super().__init__(name=name, threshold=threshold)
        _require_non_negative("usd", usd)
        self.usd = usd

    def evaluate(self, ctx: EvalContext) -> EvalResult:
        """Compare the run cost with the ceiling."""
        if ctx.cost is None:
            return self.skip("cost is unknown for at least one model call")
        within = ctx.cost <= self.usd + _COST_SLACK_USD
        reason = f"cost ${ctx.cost:.6f}, limit ${self.usd:.6f}"
        return self.score(1.0 if within else 0.0, reason)


def _require_non_negative(label: str, value: float) -> None:
    if not value >= 0:
        raise UsageError(f"{label} must be zero or more, got {value!r}.")
