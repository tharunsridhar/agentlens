"""Built-in evaluators and helpers to choose which ones to run."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path

from agentlens.errors import UsageError
from agentlens.evaluators.base import (
    DEFAULT_THRESHOLD,
    RUN_FAILED_REASON,
    EvalContext,
    EvalResult,
    EvalStatus,
    Evaluator,
)
from agentlens.evaluators.budget import MaxCost, MaxLatency, StepBudget
from agentlens.evaluators.deterministic import Contains, ExactMatch, JsonSchemaValid, Regex
from agentlens.evaluators.function import FunctionEvaluator, evaluator
from agentlens.evaluators.judge import LLMJudge
from agentlens.evaluators.trajectory import ToolArgsMatch, ToolCalled, TrajectoryMatch
from agentlens.models import Case

__all__ = [
    "DEFAULT_THRESHOLD",
    "RUN_FAILED_REASON",
    "Contains",
    "EvalContext",
    "EvalResult",
    "EvalStatus",
    "Evaluator",
    "ExactMatch",
    "FunctionEvaluator",
    "JsonSchemaValid",
    "LLMJudge",
    "MaxCost",
    "MaxLatency",
    "Regex",
    "StepBudget",
    "ToolArgsMatch",
    "ToolCalled",
    "TrajectoryMatch",
    "default_evaluators",
    "evaluator",
    "load_evaluators",
]

DEFAULT_LATENCY_SECONDS = 60


def default_evaluators(cases: Sequence[Case]) -> list[Evaluator]:
    """The evaluators used when none are configured.

    ``Contains`` and ``ToolCalled`` are included only when some case has the field they
    read. ``MaxLatency(60)`` is always included.
    """
    candidates: list[Evaluator] = [Contains(), ToolCalled()]
    chosen = [e for e in candidates if any(e.applies_to(case) for case in cases)]
    return [*chosen, MaxLatency(DEFAULT_LATENCY_SECONDS)]


def load_evaluators(path: str | Path) -> list[Evaluator]:
    """Import a Python file and return its ``EVALUATORS`` list.

    Args:
        path: File defining ``EVALUATORS = [...]``.

    Raises:
        UsageError: The file is missing, fails to import, or the list is not usable.
    """
    file = Path(path).resolve()
    if not file.is_file():
        raise UsageError(f"Evaluators file {path} was not found. Check the path.")
    module_name = f"agentlens_user_evaluators_{abs(hash(str(file)))}"
    spec = importlib.util.spec_from_file_location(module_name, file)
    if spec is None or spec.loader is None:
        raise UsageError(f"Evaluators file {path} is not a Python file. Pass a .py file.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    sys.path.insert(0, str(file.parent))
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(module_name, None)
        raise UsageError(
            f"Could not import evaluators file {path}: {type(exc).__name__}: {exc}. "
            "Fix the file and run again."
        ) from exc
    finally:
        if str(file.parent) in sys.path:
            sys.path.remove(str(file.parent))
    return _validate(getattr(module, "EVALUATORS", None), path)


def _validate(found: object, path: str | Path) -> list[Evaluator]:
    if not isinstance(found, list | tuple) or not found:
        raise UsageError(f"{path} must define a non-empty list named EVALUATORS.")
    evaluators: list[Evaluator] = []
    for index, item in enumerate(found):
        if not isinstance(item, Evaluator):
            raise UsageError(
                f"{path}: EVALUATORS[{index}] is {type(item).__name__}, not an evaluator. "
                "Create an instance such as Contains()."
            )
        evaluators.append(item)
    names = [e.name for e in evaluators]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise UsageError(
            f"{path}: evaluator names must be unique, repeated: {', '.join(duplicates)}. "
            "Pass name= to tell them apart."
        )
    return evaluators
