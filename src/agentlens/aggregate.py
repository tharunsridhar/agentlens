"""Roll per-run evaluations up into an experiment summary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from agentlens.evaluators.base import (
    DEFAULT_THRESHOLD,
    RUN_FAILED_REASON,
    EvalResult,
    EvalStatus,
)
from agentlens.models import Run, RunStatus
from agentlens.results import EvaluatorSummary, ExperimentSummary

# Keeps a mean such as (0.7 + 0.7 + 0.7) / 3 from falling just under a 0.7 threshold.
FLOAT_SLACK = 1e-9


def ok_scores(results: Sequence[EvalResult]) -> list[float]:
    """Scores of the evaluations that produced one."""
    return [r.score for r in results if r.status == EvalStatus.OK and r.score is not None]


def is_run_failure(result: EvalResult) -> bool:
    """Whether an evaluation was skipped because the agent run failed."""
    return result.status == EvalStatus.SKIPPED and result.reason == RUN_FAILED_REASON


def summarize(
    runs: Sequence[Run],
    evaluations: Mapping[str, Mapping[str, EvalResult]],
    thresholds: Mapping[str, float],
) -> ExperimentSummary:
    """Aggregate an experiment.

    Args:
        runs: Every run (one per case and trial).
        evaluations: ``run id -> evaluator name -> result``.
        thresholds: ``evaluator name -> pass threshold``; its order is kept in the output.

    A case score is the mean of its ok trial scores. A case counts toward an evaluator's
    pass rate when the evaluator applies to it, so crashed runs count as not passing and
    cases lacking the expected field are left out.
    """
    cases: dict[str, list[Run]] = {}
    for run in runs:
        cases.setdefault(run.case_key, []).append(run)
    repeated = any(len(trials) >= 2 for trials in cases.values())

    names = list(thresholds)
    for by_name in evaluations.values():
        names.extend(n for n in by_name if n not in names)

    evaluators: dict[str, EvaluatorSummary] = {}
    flakiness: dict[str, dict[str, float]] = {}
    for name in names:
        threshold = thresholds.get(name, DEFAULT_THRESHOLD)
        applicable = passed = passed_any = errors = skipped = 0
        case_scores: list[float] = []
        spreads: list[float] = []
        for case_key, trials in cases.items():
            results = [evaluations[r.id][name] for r in trials if name in evaluations.get(r.id, {})]
            errors += sum(r.status == EvalStatus.ERROR for r in results)
            skipped += sum(r.status == EvalStatus.SKIPPED for r in results)
            if not any(r.status != EvalStatus.SKIPPED or is_run_failure(r) for r in results):
                continue
            applicable += 1
            scores = ok_scores(results)
            if not scores:
                continue
            mean = float(np.mean(scores))
            case_scores.append(mean)
            passed += mean >= threshold - FLOAT_SLACK
            passed_any += max(scores) >= threshold - FLOAT_SLACK
            if len(scores) >= 2:
                spread = float(np.std(scores))
                spreads.append(spread)
                flakiness.setdefault(case_key, {})[name] = spread
        evaluators[name] = EvaluatorSummary(
            threshold=threshold,
            pass_rate=passed / applicable if applicable else None,
            mean_score=_mean(case_scores),
            cases_applicable=applicable,
            cases_passed=passed,
            errors=errors,
            skipped=skipped,
            pass_at_k=passed_any / applicable if repeated and applicable else None,
            mean_flakiness=_mean(spreads),
        )

    latencies = [r.latency_ms for r in runs if r.status == RunStatus.OK]
    tokens = [r.total_tokens for r in runs if r.total_tokens is not None]
    costs = [r.total_cost for r in runs if r.total_cost is not None]
    return ExperimentSummary(
        total_cases=len(cases),
        total_runs=len(runs),
        ok_runs=sum(r.status == RunStatus.OK for r in runs),
        error_runs=sum(r.status == RunStatus.ERROR for r in runs),
        timeout_runs=sum(r.status == RunStatus.TIMEOUT for r in runs),
        evaluators=evaluators,
        latency_p50_ms=percentile(latencies, 50),
        latency_p95_ms=percentile(latencies, 95),
        total_tokens=sum(tokens) if tokens else None,
        total_cost=sum(costs) if costs else None,
        cost_partial=any(r.cost_partial or r.total_cost is None for r in runs),
        flakiness=flakiness,
    )


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linearly interpolated percentile, or None for no values."""
    return float(np.percentile(values, q)) if values else None


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None
