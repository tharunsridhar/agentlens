"""Evaluators that check which tools the agent used, with what arguments, and in what order."""

from __future__ import annotations

import ast
import json
from collections import Counter
from collections.abc import Sequence
from typing import Any, Literal, get_args

from agentlens.errors import UsageError
from agentlens.evaluators.base import DEFAULT_THRESHOLD, EvalContext, EvalResult, Evaluator
from agentlens.models import Span, SpanKind

TrajectoryMode = Literal["strict", "subsequence", "set"]


class ToolCalled(Evaluator):
    """Fraction of ``expected.tools`` that appear among the tool spans."""

    required_field = "tools"

    def evaluate(self, ctx: EvalContext) -> EvalResult:
        """Check each expected tool name against the tools that ran."""
        expected = list(dict.fromkeys(str(t) for t in ctx.expected["tools"]))
        if not expected:
            return self.skip("expected 'tools' list is empty")
        called = [s.name for s in ctx.spans_of(SpanKind.TOOL)]
        missing = [t for t in expected if t not in called]
        found = len(expected) - len(missing)
        reason = f"{found} of {len(expected)} expected tools were called"
        if missing:
            reason += "; missing: " + ", ".join(missing)
        return self.score(found / len(expected), reason, {"missing": missing, "called": called})


class ToolArgsMatch(Evaluator):
    """Fraction of ``expected.tool_calls`` matched by a tool span.

    A span matches when it has the same tool name and its arguments contain every expected
    argument with the same value. Extra arguments are allowed.
    """

    required_field = "tool_calls"

    def evaluate(self, ctx: EvalContext) -> EvalResult:
        """Look for a matching span for each expected call."""
        expected = ctx.expected["tool_calls"]
        if not expected:
            return self.skip("expected 'tool_calls' list is empty")
        spans = ctx.spans_of(SpanKind.TOOL)
        mismatches: list[dict[str, Any]] = []
        for call in expected:
            name = str(call["name"])
            wanted = call.get("args") or {}
            actual = [_span_args(s) for s in spans if s.name == name]
            # With no expected arguments, calling the tool at all is a match.
            if not any(not wanted or _is_subset(wanted, args) for args in actual):
                mismatches.append({"name": name, "expected_args": wanted, "actual_args": actual})
        matched = len(expected) - len(mismatches)
        reason = f"{matched} of {len(expected)} expected tool calls matched"
        if mismatches:
            reason += "; " + "; ".join(_describe(m) for m in mismatches)
        return self.score(matched / len(expected), reason, {"mismatches": mismatches})


class TrajectoryMatch(Evaluator):
    """Compare the ordered tool names with ``expected.trajectory``. Score is 1.0 or 0.0.

    Args:
        mode: ``strict`` needs the exact list, ``subsequence`` needs the expected names in
            order with extras allowed, ``set`` needs every expected name (counting repeats)
            in any order.
        name: Label used in reports.
        threshold: Pass threshold.

    Raises:
        UsageError: ``mode`` is not one of the three modes.
    """

    required_field = "trajectory"

    def __init__(
        self,
        mode: TrajectoryMode = "subsequence",
        *,
        name: str | None = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        super().__init__(name=name, threshold=threshold)
        if mode not in get_args(TrajectoryMode):
            raise UsageError(f"Unknown trajectory mode {mode!r}. Use strict, subsequence or set.")
        self.mode: TrajectoryMode = mode

    def evaluate(self, ctx: EvalContext) -> EvalResult:
        """Compare tool names in start order with the expected list."""
        expected = [str(t) for t in ctx.expected["trajectory"]]
        actual = [s.name for s in ctx.spans_of(SpanKind.TOOL)]
        matched = _trajectory_matches(self.mode, expected, actual)
        verdict = "matches" if matched else "does not match"
        reason = f"trajectory {verdict} ({self.mode}): expected {expected}, got {actual}"
        details = {"mode": self.mode, "expected": expected, "actual": actual}
        return self.score(1.0 if matched else 0.0, reason, details)


def _trajectory_matches(
    mode: TrajectoryMode, expected: Sequence[str], actual: Sequence[str]
) -> bool:
    if mode == "strict":
        return list(expected) == list(actual)
    if mode == "set":
        return not Counter(expected) - Counter(actual)
    remaining = iter(actual)
    return all(name in remaining for name in expected)


def _span_args(span: Span) -> Any:
    """Return a tool span's arguments, parsing them when they were stored as text."""
    raw = span.input
    if not isinstance(raw, str):
        return raw
    for parse in (json.loads, ast.literal_eval):
        try:
            parsed = parse(raw)
        except (ValueError, SyntaxError, TypeError, RecursionError, MemoryError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return raw


def _is_subset(expected: Any, actual: Any) -> bool:
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and _is_subset(value, actual[key]) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list | tuple)
            and len(expected) == len(actual)
            and all(_is_subset(e, a) for e, a in zip(expected, actual, strict=True))
        )
    if isinstance(expected, bool) != isinstance(actual, bool):
        return False
    return bool(expected == actual)


def _describe(mismatch: dict[str, Any]) -> str:
    name = mismatch["name"]
    if not mismatch["actual_args"]:
        return f"{name} was never called"
    return f"{name} expected {mismatch['expected_args']}, got {mismatch['actual_args']}"
