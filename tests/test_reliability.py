"""A/A false positive rate and detection of a big degradation."""

from __future__ import annotations

from scripts.reliability_check import measure


async def test_comparison_ignores_noise_and_catches_real_regressions() -> None:
    result = await measure(repeats=20, simulations=200)
    variants = result["variants"]
    assert variants["A/A (no change)"]["flagged_rate"] <= 0.05
    assert variants["big degradation"]["flagged_rate"] >= 0.95
    assert variants["improvement"]["flagged_rate"] == 0
    assert abs(result["cost_only"]["quality_delta"]) < 1e-9
    assert result["cost_only"]["candidate_cost"] < result["cost_only"]["baseline_cost"]
    assert all(value >= 0.88 for value in result["ci_coverage"].values())
