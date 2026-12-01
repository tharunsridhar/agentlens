"""Comparison rules with hand-computed deltas, C-002 to C-008.

C-010 (CLI exit codes) lives with the CLI tests.
"""

from __future__ import annotations

import numpy as np
import pytest
from eval_helpers import errored, run_failed, seed_experiment
from sqlalchemy import Engine

from agentlens.aggregate import summarize
from agentlens.compare import bootstrap_ci, compare_experiments
from agentlens.errors import ExperimentNotFoundError, UsageError

# Twelve cases scored by "Contains".
#            c01  c02  c03  c04  c05  c06  c07  c08  c09   c10   c11   c12
# baseline   1.0  1.0  1.0  1.0  1.0  1.0  1.0  1.0  0.5   0.5   0.50  0.00
# candidate  0.0  0.0  0.5  0.5  0.5  0.0  1.0  1.0  0.5   0.48  0.60  0.00
# delta     -1.0 -1.0 -0.5 -0.5 -0.5 -1.0  0.0  0.0  0.0  -0.02  0.10  0.00
# sum of deltas = -4.5 - 0.02 + 0.10 = -4.42, mean = -4.42 / 12 = -0.368333...
# baseline mean = 9.5 / 12, candidate mean = 5.08 / 12
BASE = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.0]
CAND = [0.0, 0.0, 0.5, 0.5, 0.5, 0.0, 1.0, 1.0, 0.5, 0.48, 0.6, 0.0]


def table(values: list[float], name: str = "Contains") -> dict[str, dict[str, list[float]]]:
    return {f"c{i:02d}": {name: [v]} for i, v in enumerate(values, start=1)}


@pytest.fixture
def golden(engine: Engine) -> dict[str, dict[tuple[str, int], str]]:
    return {
        "base": seed_experiment(engine, "base", table(BASE)),
        "cand": seed_experiment(engine, "cand", table(CAND)),
    }


def test_c002_golden_deltas(engine: Engine, golden: dict[str, dict[tuple[str, int], str]]) -> None:
    report = compare_experiments(engine, "base", "cand")

    (contains,) = report.evaluators
    assert (report.common_cases, contains.n) == (12, 12)
    assert contains.baseline_mean == pytest.approx(9.5 / 12)
    assert contains.candidate_mean == pytest.approx(5.08 / 12)
    assert contains.mean_delta == pytest.approx(-4.42 / 12)
    assert contains.ci_reliable is True
    assert contains.ci_high is not None and contains.ci_high < 0
    assert contains.regressed is True and contains.improved is False
    assert report.warnings == []


def test_c003_cases_beyond_tolerance_are_flagged_with_their_runs(
    engine: Engine, golden: dict[str, dict[tuple[str, int], str]]
) -> None:
    report = compare_experiments(engine, "base", "cand")

    assert [d.case_key for d in report.regressed_cases] == [
        "c01", "c02", "c06", "c03", "c04", "c05",
    ]  # fmt: skip
    worst = report.regressed_cases[0]
    assert (worst.baseline_score, worst.candidate_score, worst.delta) == (1.0, 0.0, -1.0)
    assert worst.baseline_run_id == golden["base"][("c01", 0)]
    assert worst.candidate_run_id == golden["cand"][("c01", 0)]
    assert [d.case_key for d in report.improved_cases] == ["c11"]
    assert report.gate.failed is True and report.gate.exit_code == 1
    assert report.gate.reasons == ["Contains regressed: mean delta -0.368 over 12 cases"]


def test_c004_drop_within_tolerance_is_not_flagged(engine: Engine) -> None:
    seed_experiment(engine, "base", table([0.5] * 12))
    seed_experiment(engine, "cand", table([0.46] * 12))

    report = compare_experiments(engine, "base", "cand")

    assert report.regressed_cases == []
    assert report.evaluators[0].regressed is False
    assert (report.gate.failed, report.gate.exit_code) == (False, 0)


def test_a_drop_exactly_at_the_tolerance(engine: Engine) -> None:
    # 0.45 - 0.5 is -0.04999999999999999 in floating point. A case regresses at d <= -0.05,
    # an evaluator only below -0.05.
    seed_experiment(engine, "base", table([0.5] * 12))
    seed_experiment(engine, "cand", table([0.45] * 12))

    report = compare_experiments(engine, "base", "cand")

    assert len(report.regressed_cases) == 12
    assert report.evaluators[0].regressed is False
    assert report.gate.failed is False


def test_c005_bootstrap_is_reproducible_and_excludes_zero_for_a_clear_effect() -> None:
    deltas = [c - b for b, c in zip(BASE, CAND, strict=True)]

    first = bootstrap_ci(deltas)
    second = bootstrap_ci(deltas)

    rng = np.random.default_rng(0)
    means = np.asarray(deltas)[rng.integers(0, 12, size=(2000, 12))].mean(axis=1)
    assert first == second == pytest.approx(tuple(np.percentile(means, [2.5, 97.5])))
    assert first[1] < 0
    assert bootstrap_ci([-0.5] * 10) == (-0.5, -0.5)
    low, high = bootstrap_ci([1.0, -1.0] * 10)
    assert low < 0 < high


def test_bootstrap_needs_data() -> None:
    with pytest.raises(ValueError, match="at least one delta"):
        bootstrap_ci([])


def test_noisy_drop_with_zero_inside_the_interval_does_not_regress(engine: Engine) -> None:
    # Deltas: one -1.0 and eleven 0.0. Mean -0.083 is beyond tolerance, but many resamples
    # miss the single bad case, so the upper bound is 0.
    seed_experiment(engine, "base", table([1.0] * 12))
    seed_experiment(engine, "cand", table([0.0, *[1.0] * 11]))

    report = compare_experiments(engine, "base", "cand")

    (contains,) = report.evaluators
    assert contains.mean_delta == pytest.approx(-1 / 12)
    assert contains.ci_high == 0.0
    assert contains.regressed is False
    assert report.gate.failed is False
    assert [d.case_key for d in report.regressed_cases] == ["c01"]


def test_small_samples_skip_the_interval_condition(engine: Engine) -> None:
    seed_experiment(engine, "base", table([1.0] * 4))
    seed_experiment(engine, "cand", table([0.0, 1.0, 1.0, 1.0]))

    report = compare_experiments(engine, "base", "cand")

    (contains,) = report.evaluators
    assert (contains.ci_reliable, contains.regressed) == (False, True)
    assert any("low sample size, CI not reliable" in w for w in report.warnings)


def test_c006_identical_experiments(engine: Engine) -> None:
    seed_experiment(engine, "base", table(BASE))
    seed_experiment(engine, "cand", table(BASE))

    report = compare_experiments(engine, "base", "cand", tolerance=0)

    (contains,) = report.evaluators
    assert (contains.mean_delta, contains.ci_low, contains.ci_high) == (0.0, 0.0, 0.0)
    assert report.regressed_cases == [] and report.improved_cases == []
    assert report.gate.failed is False


def test_improvements_are_reported_and_never_fail_the_gate(engine: Engine) -> None:
    seed_experiment(engine, "base", table(CAND))
    seed_experiment(engine, "cand", table(BASE))

    report = compare_experiments(engine, "base", "cand")

    assert report.evaluators[0].improved is True
    assert report.improved_cases[0].delta == 1.0
    assert (report.gate.failed, report.gate.exit_code) == (False, 0)


def test_c007_different_dataset_hashes_warn_and_compare_common_cases(engine: Engine) -> None:
    seed_experiment(engine, "base", table([1.0] * 12), dataset_hash="one")
    seed_experiment(engine, "cand", table([1.0] * 11), dataset_hash="two")

    report = compare_experiments(engine, "base", "cand")

    assert any("Dataset hashes differ" in w for w in report.warnings)
    assert report.common_cases == 11


def test_c008_missing_cases_are_listed(engine: Engine) -> None:
    seed_experiment(engine, "base", table([1.0] * 12))
    candidate = table([1.0] * 11)
    candidate["new"] = {"Contains": [1.0]}
    seed_experiment(engine, "cand", candidate)

    report = compare_experiments(engine, "base", "cand")

    assert report.missing_in_candidate == ["c12"]
    assert report.missing_in_baseline == ["new"]
    assert report.evaluators[0].n == 11


def test_a_crashing_candidate_scores_zero_and_fails_the_gate(engine: Engine) -> None:
    seed_experiment(engine, "base", table([1.0] * 12))
    crashed = {f"c{i:02d}": {"Contains": [run_failed()]} for i in range(1, 13)}
    runs = seed_experiment(engine, "cand", crashed)

    report = compare_experiments(engine, "base", "cand")

    assert report.evaluators[0].mean_delta == -1.0
    assert report.regressed_cases[0].candidate_run_id == runs[("c01", 0)]
    assert report.gate.exit_code == 1


def test_trials_are_averaged_and_the_worst_trial_is_linked(engine: Engine) -> None:
    seed_experiment(engine, "base", {"c1": {"Contains": [1.0, 1.0]}})
    runs = seed_experiment(engine, "cand", {"c1": {"Contains": [1.0, 0.0]}})

    report = compare_experiments(engine, "base", "cand")

    (delta,) = report.regressed_cases
    assert (delta.candidate_score, delta.delta) == (0.5, -0.5)
    assert delta.candidate_run_id == runs[("c1", 1)]


def test_evaluator_errors_are_left_out_and_reported(engine: Engine) -> None:
    seed_experiment(engine, "base", {"c1": {"Judge": [1.0]}, "c2": {"Judge": [1.0]}})
    seed_experiment(engine, "cand", {"c1": {"Judge": [errored()]}, "c2": {"Judge": [1.0]}})

    report = compare_experiments(engine, "base", "cand")

    assert report.evaluators[0].n == 1
    assert any("candidate 1" in w and "1 cases were left out" in w for w in report.warnings)
    assert report.gate.failed is False


def test_a_gated_evaluator_without_comparable_cases_warns(engine: Engine) -> None:
    seed_experiment(engine, "base", {"c1": {"Old": [1.0]}})
    seed_experiment(engine, "cand", {"c1": {"New": [1.0]}})

    report = compare_experiments(engine, "base", "cand")

    assert [(e.name, e.n, e.mean_delta) for e in report.evaluators] == [
        ("Old", 0, None),
        ("New", 0, None),
    ]
    assert sum("was not checked" in w for w in report.warnings) == 2


def two_evaluators(a: float, b: float) -> dict[str, dict[str, list[float]]]:
    return {f"c{i:02d}": {"A": [a], "B": [b]} for i in range(1, 13)}


def test_gate_limits_which_evaluators_can_fail(engine: Engine) -> None:
    seed_experiment(engine, "base", two_evaluators(1.0, 1.0))
    seed_experiment(engine, "cand", two_evaluators(0.0, 1.0))

    only_b = compare_experiments(engine, "base", "cand", gate=["B"])
    only_a = compare_experiments(engine, "base", "cand", gate=["A"])

    assert only_b.gate.failed is False
    assert only_b.evaluators[0].regressed is True and only_b.evaluators[0].gated is False
    assert only_a.gate.failed is True


def test_fail_on_case_regression_counts_cases_once(engine: Engine) -> None:
    seed_experiment(engine, "base", {"c1": {"A": [1.0], "B": [1.0]}, "c2": {"A": [1.0]}})
    seed_experiment(engine, "cand", {"c1": {"A": [0.9], "B": [0.9]}, "c2": {"A": [1.0]}})

    one = compare_experiments(engine, "base", "cand", tolerance=0.1, fail_on_case_regression=1)
    two = compare_experiments(engine, "base", "cand", tolerance=0.1, fail_on_case_regression=2)

    assert one.gate.reasons == ["1 cases regressed (limit 1)"]
    assert two.gate.failed is False


def test_summary_values_are_used_and_status_is_flagged(engine: Engine) -> None:
    summary = summarize([], {}, {"Contains": 0.5}).model_copy(
        update={"total_cost": 0.25, "cost_partial": True, "latency_p95_ms": 42.0}
    )
    seed_experiment(engine, "base", table([1.0]), summary=summary.model_dump_json())
    seed_experiment(engine, "cand", table([1.0]), status="interrupted", latencies={"c01": 70})

    report = compare_experiments(engine, "base", "cand")

    assert (report.cost.baseline, report.cost.candidate) == (0.25, 0.001)
    assert report.cost_partial is True
    assert (report.latency_p95_ms.baseline, report.latency_p95_ms.candidate) == (42.0, 70.0)
    assert any("interrupted" in w for w in report.warnings)


def test_unknown_experiment(engine: Engine) -> None:
    seed_experiment(engine, "base", table([1.0]))

    with pytest.raises(ExperimentNotFoundError, match="missing"):
        compare_experiments(engine, "base", "missing")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"gate": ["Nope"]}, "Unknown evaluator in gate: Nope. Available: Contains"),
        ({"gate": []}, "gate list is empty"),
        ({"tolerance": -0.1}, "Tolerance must be between 0 and 1"),
        ({"fail_on_case_regression": 0}, "must be 1 or more"),
    ],
)
def test_bad_options(engine: Engine, options: dict[str, object], message: str) -> None:
    seed_experiment(engine, "base", table([1.0]))
    seed_experiment(engine, "cand", table([1.0]))

    with pytest.raises(UsageError, match=message):
        compare_experiments(engine, "base", "cand", **options)  # type: ignore[arg-type]


def test_no_common_cases(engine: Engine) -> None:
    seed_experiment(engine, "base", {"a": {"X": [1.0]}})
    seed_experiment(engine, "cand", {"b": {"X": [1.0]}})

    with pytest.raises(UsageError, match="share no case ids"):
        compare_experiments(engine, "base", "cand")
