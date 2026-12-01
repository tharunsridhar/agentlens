"""CLI behaviour and exit codes (C-010, X-002)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from agentlens.cli import app
from tests.conftest import EXAMPLE, ROOT

runner = CliRunner()
DATASET = str(EXAMPLE / "dataset.jsonl")
EVALUATORS = str(EXAMPLE / "evaluators.py")
GATE = "Contains,ExactMatch,ToolCalled,ToolArgsMatch,TrajectoryMatch,StepBudget"


@pytest.fixture(autouse=True)
def _from_repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("COLUMNS", "200")


def invoke(*args: str) -> Result:
    return runner.invoke(app, list(args))


def run_variant(attribute: str, name: str, *extra: str) -> Result:
    return invoke(
        "run",
        "--agent",
        f"examples/support_agent/graph.py:{attribute}",
        "--dataset",
        DATASET,
        "--evaluators",
        EVALUATORS,
        "--name",
        name,
        *extra,
    )


def compare(candidate: str, *extra: str) -> Result:
    return invoke("compare", "--baseline", "base", "--candidate", candidate, "--gate", GATE, *extra)


def test_good_change_passes_and_bad_change_fails_the_gate() -> None:
    for attribute, name in (
        ("app", "base"),
        ("app_improved", "good"),
        ("app_degraded", "bad"),
    ):
        done = run_variant(attribute, name)
        assert done.exit_code == 0, done.output

    good = compare("good")
    assert good.exit_code == 0, good.output
    assert "Gate passed" in good.output
    assert "Improved cases" in good.output

    bad = compare("bad")
    assert bad.exit_code == 1, bad.output
    assert "REGRESSED" in bad.output
    assert "order-01" in bad.output
    assert "/runs/" in bad.output

    as_json = compare("bad", "--json")
    assert as_json.exit_code == 1
    report = json.loads(as_json.stdout)
    assert report["gate"]["failed"] is True
    assert {c["case_key"] for c in report["regressed_cases"]} >= {"order-01", "refund-01"}


def test_run_prints_summary_and_report_formats() -> None:
    done = run_variant("app", "base")
    assert done.exit_code == 0, done.output
    assert "Contains" in done.output and "Saved to" in done.output

    markdown = invoke("report", "--experiment", "base")
    assert markdown.exit_code == 0
    assert "| Contains |" in markdown.output
    assert "## Failed runs" in markdown.output

    as_json = invoke("report", "--experiment", "base", "--format", "json")
    assert json.loads(as_json.stdout)["summary"]["total_cases"] == 30


def test_default_evaluators_are_used_without_a_file() -> None:
    done = invoke(
        "run",
        "--agent",
        "examples.support_agent.graph:app",
        "--dataset",
        DATASET,
        "--name",
        "defaults",
    )
    assert done.exit_code == 0, done.output
    for name in ("Contains", "ToolCalled", "MaxLatency"):
        assert name in done.output


def test_existing_name_is_a_usage_error_until_overwrite() -> None:
    assert run_variant("app", "base").exit_code == 0
    again = run_variant("app", "base")
    assert again.exit_code == 2
    assert "--overwrite" in again.output
    assert run_variant("app", "base", "--overwrite").exit_code == 0


@pytest.mark.parametrize(
    "args",
    [
        ("run", "--agent", "nope.py:app", "--dataset", DATASET, "--name", "x"),
        (
            "run",
            "--agent",
            "examples.support_agent.graph:app",
            "--dataset",
            "no.jsonl",
            "--name",
            "x",
        ),
        ("report", "--experiment", "ghost"),
        ("compare", "--baseline", "a", "--candidate", "b"),
        ("datasets", "validate", "no.jsonl"),
        ("run",),
    ],
)
def test_usage_errors_exit_2(args: tuple[str, ...]) -> None:
    assert invoke(*args).exit_code == 2


def test_unknown_experiment_after_database_exists() -> None:
    assert run_variant("app", "base").exit_code == 0
    missing = compare("ghost")
    assert missing.exit_code == 2
    assert "ghost" in missing.output


def test_runtime_error_exits_3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    broken = tmp_path / "broken.db"
    broken.write_bytes(b"this is not a database" * 100)
    monkeypatch.setenv("AGENTLENS_DB", str(broken))
    result = invoke("report", "--experiment", "x")
    assert result.exit_code == 3, result.output


def test_validate_and_version() -> None:
    ok = invoke("datasets", "validate", DATASET)
    assert ok.exit_code == 0
    assert "30 cases" in ok.output and "Hash:" in ok.output
    assert invoke("--version").output.startswith("agentlens ")
