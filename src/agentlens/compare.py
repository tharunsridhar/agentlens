"""Compare a candidate experiment with a baseline and decide whether the CI gate fails."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from agentlens.aggregate import is_run_failure, ok_scores, percentile
from agentlens.db import (
    CaseResultRow,
    EvaluationRow,
    ExperimentRow,
    get_experiment,
    load_json,
    session_scope,
)
from agentlens.errors import ExperimentNotFoundError, UsageError
from agentlens.evaluators.base import EvalResult, EvalStatus
from agentlens.models import ExperimentStatus, RunStatus
from agentlens.results import (
    CaseDelta,
    CompareReport,
    EvaluatorComparison,
    ExperimentSummary,
    GateResult,
    Pair,
)

DEFAULT_TOLERANCE = 0.05
RESAMPLES = 2000
SEED = 0
MIN_CASES_FOR_CI = 10
ROUNDING = 9


@dataclass
class _Trial:
    run_id: str
    result: EvalResult


@dataclass
class _Side:
    """Everything the comparison needs from one experiment."""

    name: str
    status: str
    dataset_hash: str
    summary: ExperimentSummary | None
    case_keys: set[str] = field(default_factory=set)
    trials: dict[str, dict[str, list[_Trial]]] = field(default_factory=dict)
    cost: float | None = None
    cost_partial: bool = False
    latency_p95_ms: float | None = None

    @property
    def evaluator_names(self) -> list[str]:
        ordered = list(self.summary.evaluators) if self.summary else []
        found = sorted({name for by_name in self.trials.values() for name in by_name})
        return ordered + [n for n in found if n not in ordered]

    def results(self, evaluator: str, case_key: str) -> list[_Trial]:
        return self.trials.get(case_key, {}).get(evaluator, [])


def bootstrap_ci(
    deltas: Sequence[float],
    *,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of the mean of paired deltas.

    Args:
        deltas: Candidate minus baseline, one value per case.
        resamples: Number of bootstrap resamples.
        seed: Seed of the random generator, so results are reproducible.
        level: Confidence level.

    Raises:
        ValueError: ``deltas`` is empty.
    """
    if not deltas:
        raise ValueError("bootstrap_ci needs at least one delta.")
    values = np.asarray(deltas, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(resamples, len(values)))
    means = values[indices].mean(axis=1)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high)


def compare_experiments(
    engine: Engine,
    baseline: str,
    candidate: str,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    gate: list[str] | None = None,
    fail_on_case_regression: int | None = None,
) -> CompareReport:
    """Compare two stored experiments on their common cases.

    A case regressed on an evaluator when its score dropped by at least ``tolerance``. An
    evaluator regressed when its mean delta is below ``-tolerance`` and, with ten or more
    paired cases, the whole bootstrap interval is below zero. A case whose runs all failed
    on one side scores 0 on that side. Evaluator errors are left out and reported.

    Args:
        engine: Database holding both experiments.
        baseline: Name of the reference experiment.
        candidate: Name of the experiment under test.
        tolerance: Score drop treated as noise.
        gate: Evaluators that can fail the gate. Defaults to all of them.
        fail_on_case_regression: Also fail when at least this many cases regressed on a
            gated evaluator.

    Raises:
        ExperimentNotFoundError: Either name does not exist.
        UsageError: Invalid options, unknown gate names or no common cases.
    """
    _check_options(tolerance, gate, fail_on_case_regression)
    with session_scope(engine) as session:
        base = _load_side(session, baseline)
        cand = _load_side(session, candidate)

    common = sorted(base.case_keys & cand.case_keys)
    if not common:
        raise UsageError(
            f"'{baseline}' and '{candidate}' share no case ids, so there is nothing to "
            "compare. Run both experiments on the same dataset."
        )
    names = base.evaluator_names
    names += [n for n in cand.evaluator_names if n not in names]
    gated = _gated_names(gate, names)

    warnings = _experiment_warnings(base, cand)
    comparisons: list[EvaluatorComparison] = []
    regressed: list[CaseDelta] = []
    improved: list[CaseDelta] = []
    small: list[str] = []
    for name in names:
        deltas: list[float] = []
        base_scores: list[float] = []
        cand_scores: list[float] = []
        for case_key in common:
            base_trials = base.results(name, case_key)
            cand_trials = cand.results(name, case_key)
            before = _case_score(base_trials)
            after = _case_score(cand_trials)
            if before is None or after is None:
                continue
            delta = round(after - before, ROUNDING)
            base_scores.append(before)
            cand_scores.append(after)
            deltas.append(delta)
            worse = delta < 0 and delta <= -tolerance
            better = delta > 0 and delta >= tolerance
            if worse or better:
                entry = CaseDelta(
                    case_key=case_key,
                    evaluator=name,
                    baseline_score=before,
                    candidate_score=after,
                    delta=delta,
                    baseline_run_id=_representative(base_trials, highest=worse),
                    candidate_run_id=_representative(cand_trials, highest=better),
                )
                (regressed if worse else improved).append(entry)
        comparison = _compare_evaluator(
            name, name in gated, base_scores, cand_scores, deltas, tolerance
        )
        comparisons.append(comparison)
        error_warning = _error_warning(name, base, cand, common)
        if error_warning:
            warnings.append(error_warning)
        if not deltas and name in gated:
            warnings.append(
                f"{name}: no case has a score in both experiments, so it was not checked."
            )
        elif deltas and not comparison.ci_reliable:
            small.append(f"{name} ({len(deltas)} cases)")
    if small:
        warnings.append("low sample size, CI not reliable: " + ", ".join(small))

    regressed.sort(key=lambda d: (d.delta, d.case_key, d.evaluator))
    improved.sort(key=lambda d: (-d.delta, d.case_key, d.evaluator))
    return CompareReport(
        baseline=baseline,
        candidate=candidate,
        tolerance=tolerance,
        common_cases=len(common),
        missing_in_candidate=sorted(base.case_keys - cand.case_keys),
        missing_in_baseline=sorted(cand.case_keys - base.case_keys),
        warnings=warnings,
        evaluators=comparisons,
        regressed_cases=regressed,
        improved_cases=improved,
        cost=Pair(baseline=base.cost, candidate=cand.cost),
        cost_partial=base.cost_partial or cand.cost_partial,
        latency_p95_ms=Pair(baseline=base.latency_p95_ms, candidate=cand.latency_p95_ms),
        gate=_gate(comparisons, regressed, fail_on_case_regression),
    )


def _check_options(
    tolerance: float, gate: list[str] | None, fail_on_case_regression: int | None
) -> None:
    if not 0 <= tolerance <= 1:
        raise UsageError(f"Tolerance must be between 0 and 1, got {tolerance}.")
    if gate is not None and not gate:
        raise UsageError("The gate list is empty. Name at least one evaluator or omit it.")
    if fail_on_case_regression is not None and fail_on_case_regression < 1:
        raise UsageError("The case regression limit must be 1 or more.")


def _gated_names(gate: list[str] | None, names: list[str]) -> set[str]:
    if gate is None:
        return set(names)
    unknown = [g for g in gate if g not in names]
    if unknown:
        available = ", ".join(names) or "none"
        raise UsageError(
            f"Unknown evaluator in gate: {', '.join(unknown)}. Available: {available}."
        )
    return set(gate)


def _load_side(session: Session, name: str) -> _Side:
    experiment: ExperimentRow | None = get_experiment(session, name)
    if experiment is None:
        raise ExperimentNotFoundError(name)
    stored = load_json(experiment.summary_json)
    summary = ExperimentSummary.model_validate(stored) if stored else None
    side = _Side(
        name=name,
        status=experiment.status,
        dataset_hash=experiment.dataset_hash,
        summary=summary,
    )
    runs = session.scalars(
        select(CaseResultRow)
        .where(CaseResultRow.experiment_id == experiment.id)
        .order_by(CaseResultRow.case_key, CaseResultRow.trial_idx)
    ).all()
    side.case_keys = {r.case_key for r in runs}

    evaluations = session.execute(
        select(EvaluationRow, CaseResultRow.case_key)
        .join(CaseResultRow, EvaluationRow.case_result_id == CaseResultRow.id)
        .where(CaseResultRow.experiment_id == experiment.id)
        .order_by(CaseResultRow.case_key, CaseResultRow.trial_idx)
    ).all()
    for row, case_key in evaluations:
        result = EvalResult(
            status=EvalStatus(row.status),
            score=row.score,
            passed=row.passed,
            reason=row.reason,
        )
        by_name = side.trials.setdefault(case_key, {})
        by_name.setdefault(row.evaluator, []).append(_Trial(row.case_result_id, result))

    if summary:
        side.cost = summary.total_cost
        side.cost_partial = summary.cost_partial
        side.latency_p95_ms = summary.latency_p95_ms
    else:
        costs = [r.total_cost for r in runs if r.total_cost is not None]
        side.cost = sum(costs) if costs else None
        side.cost_partial = any(r.cost_partial or r.total_cost is None for r in runs)
        side.latency_p95_ms = percentile(
            [r.latency_ms for r in runs if r.status == RunStatus.OK.value], 95
        )
    return side


def _case_score(trials: Sequence[_Trial]) -> float | None:
    """Mean ok score; 0.0 when every trial's run failed; otherwise unknown."""
    results = [t.result for t in trials]
    scores = ok_scores(results)
    if scores:
        return float(np.mean(scores))
    if results and all(is_run_failure(r) for r in results):
        return 0.0
    return None


def _representative(trials: Sequence[_Trial], *, highest: bool) -> str | None:
    """The run that best illustrates a change: the best or the worst scoring trial."""
    scored: list[tuple[float, str]] = []
    for trial in trials:
        if trial.result.score is not None:
            scored.append((trial.result.score, trial.run_id))
        elif is_run_failure(trial.result):
            scored.append((-1.0, trial.run_id))
    if not scored:
        return None
    pick = max if highest else min
    return pick(scored, key=lambda item: item[0])[1]


def _compare_evaluator(
    name: str,
    gated: bool,
    base_scores: list[float],
    cand_scores: list[float],
    deltas: list[float],
    tolerance: float,
) -> EvaluatorComparison:
    if not deltas:
        return EvaluatorComparison(
            name=name,
            gated=gated,
            n=0,
            baseline_mean=None,
            candidate_mean=None,
            mean_delta=None,
        )
    mean_delta = round(float(np.mean(deltas)), ROUNDING)
    low, high = (round(v, ROUNDING) for v in bootstrap_ci(deltas))
    reliable = len(deltas) >= MIN_CASES_FOR_CI
    return EvaluatorComparison(
        name=name,
        gated=gated,
        n=len(deltas),
        baseline_mean=float(np.mean(base_scores)),
        candidate_mean=float(np.mean(cand_scores)),
        mean_delta=mean_delta,
        ci_low=low,
        ci_high=high,
        ci_reliable=reliable,
        regressed=mean_delta < -tolerance and (not reliable or high < 0),
        improved=mean_delta > tolerance and (not reliable or low > 0),
    )


def _experiment_warnings(base: _Side, cand: _Side) -> list[str]:
    warnings = []
    if base.dataset_hash != cand.dataset_hash:
        warnings.append(
            "Dataset hashes differ: the experiments ran on different dataset versions. "
            "Only common cases are compared."
        )
    for side in (base, cand):
        if side.status != ExperimentStatus.COMPLETED.value:
            warnings.append(
                f"Experiment '{side.name}' has status {side.status}, so it may be incomplete."
            )
    missing = len(base.case_keys - cand.case_keys)
    extra = len(cand.case_keys - base.case_keys)
    if missing or extra:
        warnings.append(
            f"{missing} cases are missing in the candidate and {extra} in the baseline."
        )
    return warnings


def _error_warning(name: str, base: _Side, cand: _Side, common: list[str]) -> str | None:
    counts = []
    left_out: set[str] = set()
    for side in (base, cand):
        errors = 0
        for case_key in common:
            trials = side.results(name, case_key)
            failed = sum(t.result.status == EvalStatus.ERROR for t in trials)
            errors += failed
            if failed and _case_score(trials) is None:
                left_out.add(case_key)
        counts.append(errors)
    if not any(counts):
        return None
    return (
        f"{name}: evaluator errors (baseline {counts[0]}, candidate {counts[1]}); "
        f"{len(left_out)} cases were left out of the comparison."
    )


def _gate(
    comparisons: list[EvaluatorComparison],
    regressed: list[CaseDelta],
    fail_on_case_regression: int | None,
) -> GateResult:
    reasons = [
        f"{c.name} regressed: mean delta {c.mean_delta:+.3f} over {c.n} cases"
        for c in comparisons
        if c.gated and c.regressed
    ]
    if fail_on_case_regression is not None:
        gated = {c.name for c in comparisons if c.gated}
        count = len({d.case_key for d in regressed if d.evaluator in gated})
        if count >= fail_on_case_regression:
            reasons.append(f"{count} cases regressed (limit {fail_on_case_regression})")
    failed = bool(reasons)
    return GateResult(failed=failed, reasons=reasons, exit_code=1 if failed else 0)
