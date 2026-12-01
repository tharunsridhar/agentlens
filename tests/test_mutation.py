"""Deterministic evaluators must catch injected faults without false alarms."""

from __future__ import annotations

from scripts.mutation_check import measure


def test_evaluators_catch_injected_faults() -> None:
    result = measure()
    assert result["total"] > 200
    assert result["catch_rate"] >= 0.95, result["missed"]
    assert result["false_alarm_rate"] <= 0.02
