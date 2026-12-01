"""Build the ``agentlens report`` output."""

from __future__ import annotations

from typing import Any

from sqlalchemy import Engine

from agentlens.db import load_json, session_scope
from agentlens.store import (
    evaluations_by_run,
    list_case_results,
    parse_summary,
    require_experiment,
    run_failed,
)


def build_report(engine: Engine, name: str) -> dict[str, Any]:
    """Collect one experiment's metadata, aggregates and failed runs."""
    with session_scope(engine) as session:
        experiment = require_experiment(session, name)
        summary = parse_summary(experiment)
        evaluations = evaluations_by_run(session, experiment.id)
        failures = []
        runs = list_case_results(session, experiment.id)
        for run in runs:
            rows = evaluations.get(run.id, [])
            if not run_failed(run.status, rows):
                continue
            failures.append(
                {
                    "case_key": run.case_key,
                    "trial_idx": run.trial_idx,
                    "run_id": run.id,
                    "status": run.status,
                    "error": run.error,
                    "failed": [
                        {"evaluator": e.evaluator, "score": e.score, "reason": e.reason}
                        for e in rows
                        if e.passed is False
                    ],
                }
            )
        return {
            "name": experiment.name,
            "status": experiment.status,
            "dataset_name": experiment.dataset_name,
            "dataset_hash": experiment.dataset_hash,
            "git_sha": experiment.git_sha,
            "versions": load_json(experiment.versions_json),
            "started_at": experiment.started_at.isoformat(),
            "finished_at": experiment.finished_at.isoformat() if experiment.finished_at else None,
            "summary": summary.model_dump() if summary else None,
            "failures": failures,
            # Single traced runs have no aggregate, so list them instead.
            "runs": []
            if summary
            else [
                {
                    "run_id": run.id,
                    "case_key": run.case_key,
                    "status": run.status,
                    "latency_ms": run.latency_ms,
                    "total_tokens": run.total_tokens,
                }
                for run in runs
            ],
        }


def _number(value: float | None, pattern: str = "{:.3f}") -> str:
    return "n/a" if value is None else pattern.format(value)


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _dataset(report: dict[str, Any]) -> str:
    if not report["dataset_name"]:
        return "none (single traced runs)"
    return f"{report['dataset_name']} ({report['dataset_hash'][:12]})"


def to_markdown(report: dict[str, Any]) -> str:
    """Render a report as Markdown."""
    lines = [
        f"# Experiment {report['name']}",
        "",
        f"- Status: {report['status']}",
        f"- Dataset: {_dataset(report)}",
        f"- Started: {report['started_at']}",
        f"- Git commit: {report['git_sha'] or 'not available'}",
    ]
    summary = report["summary"]
    if summary is None:
        lines += ["", "## Traced runs", ""]
        lines += [
            f"- `{run['case_key']}` run `{run['run_id']}`: {run['status']}, {run['latency_ms']} ms"
            for run in report["runs"]
        ] or ["No results yet."]
        return "\n".join([*lines, ""])
    cost = _number(summary["total_cost"], "${:.6f}")
    if summary["cost_partial"]:
        cost += " (partial: some model prices are unknown)"
    lines += [
        f"- Runs: {summary['total_runs']} ({summary['ok_runs']} ok, "
        f"{summary['error_runs']} error, {summary['timeout_runs']} timeout)",
        f"- Latency p50 / p95: {_number(summary['latency_p50_ms'], '{:.0f} ms')} / "
        f"{_number(summary['latency_p95_ms'], '{:.0f} ms')}",
        f"- Total cost: {cost}",
        "",
        "## Evaluators",
        "",
        "| Evaluator | Pass rate | Mean score | Passed | Errors |",
        "|---|---|---|---|---|",
    ]
    for name, item in summary["evaluators"].items():
        lines.append(
            f"| {_cell(name)} | {_number(item['pass_rate'], '{:.1%}')} | "
            f"{_number(item['mean_score'])} | "
            f"{item['cases_passed']}/{item['cases_applicable']} | {item['errors']} |"
        )
    lines += ["", "## Failed runs", ""]
    if not report["failures"]:
        lines.append("None.")
    for failure in report["failures"]:
        why = failure["error"] or "; ".join(
            f"{f['evaluator']}: {f['reason'] or f['score']}" for f in failure["failed"]
        )
        lines.append(
            f"- `{failure['case_key']}` trial {failure['trial_idx']}, run "
            f"`{failure['run_id']}`: {_cell(why)}"
        )
    return "\n".join([*lines, ""])
