"""Experiment aggregates with hand-computed values, C-001 and C-009."""

from __future__ import annotations

import pytest
from eval_helpers import errored, make_run, not_applicable, run_failed, scored

from agentlens.aggregate import summarize
from agentlens.evaluators import EvalResult
from agentlens.models import Run, RunStatus


def test_c001_golden_experiment() -> None:
    # Four cases, one trial each. Evaluator "A" with threshold 0.5.
    #   c1 score 1.0 (pass), c2 score 0.5 (pass), c3 score 0.25 (fail), c4 run failed.
    #   pass_rate  = 2 / 4 = 0.5
    #   mean_score = (1.0 + 0.5 + 0.25) / 3 = 0.58333...
    # Evaluator "B" applies to c1 and c2 only: scores 1.0 and 0.0.
    #   pass_rate  = 1 / 2, mean = 0.5
    # Latency over ok runs [100, 200, 300]: p50 = 200, p95 = index 1.9 = 200 + 0.9 * 100 = 290.
    runs = [
        make_run("c1", latency_ms=100, tokens=10, cost=0.001),
        make_run("c2", latency_ms=200, tokens=20, cost=0.002),
        make_run("c3", latency_ms=300, tokens=30, cost=0.003),
        make_run("c4", status=RunStatus.ERROR, latency_ms=900, tokens=None, cost=0.0),
    ]
    values: list[tuple[EvalResult, EvalResult]] = [
        (scored(1.0), scored(1.0)),
        (scored(0.5), scored(0.0)),
        (scored(0.25), not_applicable()),
        (run_failed(), not_applicable()),
    ]
    evaluations = {r.id: {"A": a, "B": b} for r, (a, b) in zip(runs, values, strict=True)}

    summary = summarize(runs, evaluations, {"A": 0.5, "B": 0.5})

    assert (summary.total_cases, summary.total_runs) == (4, 4)
    assert (summary.ok_runs, summary.error_runs, summary.timeout_runs) == (3, 1, 0)
    a, b = summary.evaluators["A"], summary.evaluators["B"]
    assert (a.cases_applicable, a.cases_passed, a.pass_rate) == (4, 2, 0.5)
    assert a.mean_score == pytest.approx(1.75 / 3)
    assert (a.skipped, a.errors, a.pass_at_k, a.mean_flakiness) == (1, 0, None, None)
    assert (b.cases_applicable, b.pass_rate, b.mean_score, b.skipped) == (2, 0.5, 0.5, 2)
    assert summary.latency_p50_ms == 200
    assert summary.latency_p95_ms == pytest.approx(290)
    assert summary.total_tokens == 60
    assert summary.total_cost == pytest.approx(0.006)
    assert summary.cost_partial is False
    assert summary.flakiness == {}
    assert list(summary.evaluators) == ["A", "B"]


def test_c009_pass_at_k_and_flakiness() -> None:
    # One case, three trials with scores 1, 0, 0 and threshold 0.5.
    #   case score = 1/3 -> not passed, pass_at_3 = 1.0
    #   population std = sqrt(((2/3)^2 + 2 * (1/3)^2) / 3) = sqrt(2/9) = 0.4714045...
    runs = [make_run("c1", t) for t in range(3)]
    evaluations = {r.id: {"A": scored(v)} for r, v in zip(runs, [1.0, 0.0, 0.0], strict=True)}

    summary = summarize(runs, evaluations, {"A": 0.5})

    a = summary.evaluators["A"]
    assert a.mean_score == pytest.approx(1 / 3)
    assert (a.pass_rate, a.pass_at_k) == (0.0, 1.0)
    assert a.mean_flakiness == pytest.approx((2 / 9) ** 0.5)
    assert summary.flakiness == {"c1": {"A": pytest.approx((2 / 9) ** 0.5)}}


def test_case_score_ignores_trials_without_an_ok_evaluation() -> None:
    runs = [make_run("c1", 0), make_run("c1", 1, status=RunStatus.TIMEOUT), make_run("c1", 2)]
    results = [scored(1.0), run_failed(), errored()]
    evaluations = {r.id: {"A": e} for r, e in zip(runs, results, strict=True)}

    summary = summarize(runs, evaluations, {"A": 0.5})

    a = summary.evaluators["A"]
    assert (a.mean_score, a.pass_rate, a.errors, a.skipped) == (1.0, 1.0, 1, 1)
    assert summary.timeout_runs == 1


def test_errored_only_cases_count_as_not_passing_without_a_zero_score() -> None:
    runs = [make_run("c1"), make_run("c2")]
    evaluations = {runs[0].id: {"J": errored()}, runs[1].id: {"J": scored(1.0)}}

    j = summarize(runs, evaluations, {"J": 0.5}).evaluators["J"]

    assert (j.pass_rate, j.mean_score, j.errors) == (0.5, 1.0, 1)


def test_threshold_is_not_lost_to_float_rounding() -> None:
    runs = [make_run("c1", t) for t in range(3)]
    evaluations = {r.id: {"A": scored(0.7)} for r in runs}

    assert summarize(runs, evaluations, {"A": 0.7}).evaluators["A"].pass_rate == 1.0


def test_inapplicable_evaluator_has_no_rate_and_unknown_cost_is_partial() -> None:
    runs = [make_run("c1", cost=None, tokens=None, partial=True)]
    evaluations = {runs[0].id: {"A": not_applicable()}}

    summary = summarize(runs, evaluations, {"A": 0.5})

    a = summary.evaluators["A"]
    assert (a.pass_rate, a.mean_score, a.cases_applicable) == (None, None, 0)
    assert (summary.total_cost, summary.total_tokens, summary.cost_partial) == (None, None, True)


def test_evaluators_missing_from_thresholds_are_still_reported() -> None:
    runs = [make_run("c1")]

    summary = summarize(runs, {runs[0].id: {"Extra": scored(0.5)}}, {})

    assert summary.evaluators["Extra"].threshold == 0.5


def test_no_runs() -> None:
    empty: list[Run] = []

    summary = summarize(empty, {}, {"A": 0.5})

    assert summary.total_cases == 0
    assert summary.evaluators["A"].pass_rate is None
    assert summary.latency_p50_ms is None
    assert summary.cost_partial is False
