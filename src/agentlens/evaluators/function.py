"""Turn a plain Python function into an evaluator."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import overload

from agentlens.evaluators.base import (
    DEFAULT_THRESHOLD,
    EvalContext,
    EvalResult,
    EvalStatus,
    Evaluator,
)

ScoreFunction = Callable[[EvalContext], "float | bool | EvalResult"]


class FunctionEvaluator(Evaluator):
    """Evaluator backed by a function.

    The function receives an ``EvalContext`` and returns a bool, a number in [0, 1] or an
    ``EvalResult``.

    Args:
        function: The scoring function.
        name: Label used in reports. Defaults to the function name.
        threshold: Pass threshold.
        required_field: Expected key the case must have, otherwise the case is skipped.
        version: Stored with every score. Change it when the logic changes.
    """

    def __init__(
        self,
        function: ScoreFunction,
        *,
        name: str | None = None,
        threshold: float = DEFAULT_THRESHOLD,
        required_field: str | None = None,
        version: str = "1",
    ) -> None:
        default_name = getattr(function, "__name__", type(function).__name__)
        super().__init__(name=name or default_name, threshold=threshold)
        self.function = function
        self.required_field = required_field
        self.version = version

    def evaluate(self, ctx: EvalContext) -> EvalResult:
        """Call the function and normalize what it returns."""
        value: object = self.function(ctx)
        if isinstance(value, EvalResult):
            if value.status != EvalStatus.OK:
                return value
            if value.score is None:
                return self.error("evaluator returned an ok result without a score")
            if value.passed is None:
                return value.model_copy(update={"passed": value.score >= self.threshold})
            return value
        if isinstance(value, int | float):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                return self.error(f"evaluator returned {value!r}; scores must be between 0 and 1")
            return self.score(float(value))
        return self.error(
            f"evaluator returned {type(value).__name__}; return a bool, a number or EvalResult"
        )


@overload
def evaluator(target: ScoreFunction) -> FunctionEvaluator: ...


@overload
def evaluator(
    target: str | None = None,
    *,
    name: str | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    required_field: str | None = None,
    version: str = "1",
) -> Callable[[ScoreFunction], FunctionEvaluator]: ...


def evaluator(
    target: ScoreFunction | str | None = None,
    *,
    name: str | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    required_field: str | None = None,
    version: str = "1",
) -> FunctionEvaluator | Callable[[ScoreFunction], FunctionEvaluator]:
    """Decorator form of ``FunctionEvaluator``.

    Use it bare (``@evaluator``) or with options (``@evaluator("short", threshold=1.0)``).
    """

    def wrap(function: ScoreFunction) -> FunctionEvaluator:
        label = target if isinstance(target, str) else name
        return FunctionEvaluator(
            function,
            name=label,
            threshold=threshold,
            required_field=required_field,
            version=version,
        )

    if callable(target):
        return wrap(target)
    return wrap
