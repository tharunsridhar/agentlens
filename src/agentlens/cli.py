"""The ``agentlens`` command line.

Exit codes: 0 success, 1 regression detected, 2 usage or configuration error, 3 runtime error.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from agentlens import __version__, config
from agentlens.errors import UsageError
from agentlens.results import CaseDelta, CompareReport, ExperimentSummary

EXIT_OK = 0
EXIT_REGRESSION = 1
EXIT_USAGE = 2
EXIT_RUNTIME = 3
PIPE_WIDTH = 120

app = typer.Typer(
    help="Trace and evaluate LangGraph agents.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
datasets_app = typer.Typer(help="Work with dataset files.", no_args_is_help=True)
app.add_typer(datasets_app, name="datasets")


class ReportFormat(StrEnum):
    MD = "md"
    JSON = "json"


def _console(stderr: bool = False) -> Console:
    console = Console(stderr=stderr, highlight=False)
    if not console.is_terminal:
        # CI logs and pipes report 80 columns, which cuts evaluator names off.
        console.width = max(console.width, PIPE_WIDTH)
    return console


def _fail(message: str, code: int) -> typer.Exit:
    _console(stderr=True).print(f"Error: {escape(message)}", soft_wrap=True)
    return typer.Exit(code)


@contextmanager
def _exit_codes() -> Iterator[None]:
    """Turn exceptions into the documented exit codes."""
    try:
        yield
    except typer.Exit:
        raise
    except UsageError as exc:
        raise _fail(str(exc), EXIT_USAGE) from exc
    except KeyboardInterrupt as exc:
        raise _fail("Interrupted. Finished runs were kept.", EXIT_RUNTIME) from exc
    except Exception as exc:
        logging.getLogger("agentlens").debug("runtime error", exc_info=True)
        raise _fail(f"{type(exc).__name__}: {exc}", EXIT_RUNTIME) from exc


def _require_database() -> Path:
    path = config.db_path()
    if not path.is_file():
        raise UsageError(f"No database at {path}. Run an experiment first or set AGENTLENS_DB.")
    return path


def _version(show: bool) -> None:
    if show:
        typer.echo(f"agentlens {__version__}")
        raise typer.Exit()


@app.callback()
def root(
    version: bool = typer.Option(
        False, "--version", callback=_version, is_eager=True, help="Show the version."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show log messages."),
) -> None:
    """AgentLens command line."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _number(value: float | None, pattern: str = "{:.3f}") -> str:
    return "n/a" if value is None else pattern.format(value)


def _print_summary(name: str, summary: ExperimentSummary) -> None:
    out = _console()
    table = Table(title=f"Experiment {escape(name)}")
    for column in ("Evaluator", "Pass rate", "Mean score", "Passed", "Errors"):
        first = column == "Evaluator"
        table.add_column(column, justify="left" if first else "right", overflow="fold")
    for evaluator, item in summary.evaluators.items():
        table.add_row(
            escape(evaluator),
            _percent(item.pass_rate),
            _number(item.mean_score),
            f"{item.cases_passed}/{item.cases_applicable}",
            str(item.errors),
        )
    out.print(table)
    cost = _number(summary.total_cost, "${:.6f}") + (" (partial)" if summary.cost_partial else "")
    out.print(
        f"Runs: {summary.total_runs} ({summary.ok_runs} ok, {summary.error_runs} error, "
        f"{summary.timeout_runs} timeout). Latency p50 "
        f"{_number(summary.latency_p50_ms, '{:.0f} ms')}, p95 "
        f"{_number(summary.latency_p95_ms, '{:.0f} ms')}. Cost {cost}.",
        soft_wrap=True,
    )


@app.command()
def run(
    agent: str = typer.Option(..., "--agent", help="module_or_file.py:attribute"),
    dataset: Path = typer.Option(..., "--dataset", help="JSONL dataset file."),
    name: str = typer.Option(..., "--name", help="Unique experiment name."),
    evaluators: Path | None = typer.Option(
        None, "--evaluators", help="Python file that defines EVALUATORS."
    ),
    trials: int = typer.Option(1, "--trials", help="Runs per case."),
    concurrency: int = typer.Option(4, "--concurrency", help="Runs in flight at once."),
    timeout: float = typer.Option(120.0, "--timeout", help="Seconds per run."),
    output_key: str = typer.Option(
        "output", "--output-key", help="Key to read from a dict the agent returns."
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace the same name."),
) -> None:
    """Run an agent over a dataset and score it."""
    with _exit_codes():
        from agentlens.datasets import load_dataset
        from agentlens.evaluators import default_evaluators, load_evaluators
        from agentlens.loading import load_agent
        from agentlens.runner import RunOptions, run_experiment

        loaded = load_dataset(dataset)
        target = load_agent(agent)
        scorers = load_evaluators(evaluators) if evaluators else default_evaluators(loaded.cases)
        options = RunOptions(
            trials=trials,
            concurrency=concurrency,
            timeout=timeout,
            output_key=output_key,
            overwrite=overwrite,
        )
        err = _console(stderr=True)
        with err.status(f"Running {len(loaded.cases)} cases") as status:
            result = run_experiment(
                target,
                loaded,
                name,
                scorers,
                options=options,
                extra_config={
                    "agent": agent,
                    "evaluators_file": str(evaluators) if evaluators else None,
                },
                on_progress=lambda done, total: status.update(f"Finished {done}/{total} runs"),
            )
        _print_summary(result.name, result.summary)
        typer.echo(f"Saved to {config.db_path()}")


def _print_cases(title: str, deltas: list[CaseDelta]) -> None:
    """One line per case: which evaluators moved, and the candidate run to open."""
    if not deltas:
        return
    grouped: dict[str, list[CaseDelta]] = {}
    for delta in deltas:
        grouped.setdefault(delta.case_key, []).append(delta)
    out = _console()
    out.print(f"{title} ({len(grouped)}):")
    for case_key, items in grouped.items():
        changes = ", ".join(
            f"{d.evaluator} {d.baseline_score:.2f} -> {d.candidate_score:.2f}" for d in items
        )
        run_id = items[0].candidate_run_id
        out.print(f"  {escape(case_key)}: {escape(changes)}", soft_wrap=True)
        if run_id:
            out.print(f"    /runs/{run_id}", soft_wrap=True)


def _print_comparison(report: CompareReport) -> None:
    out = _console()
    for warning in report.warnings:
        out.print(f"Warning: {escape(warning)}", soft_wrap=True)
    table = Table(
        title=f"{escape(report.candidate)} vs {escape(report.baseline)} "
        f"({report.common_cases} common cases)"
    )
    for column in ("Evaluator", "Baseline", "Candidate", "Delta", "95% CI", "Result"):
        text = column in ("Evaluator", "Result")
        table.add_column(column, justify="left" if text else "right", overflow="fold")
    for item in report.evaluators:
        interval = (
            f"[{item.ci_low:+.3f}, {item.ci_high:+.3f}]"
            if item.ci_low is not None and item.ci_high is not None
            else "n/a"
        )
        verdict = "REGRESSED" if item.regressed else "improved" if item.improved else "ok"
        if not item.gated:
            verdict += " (not gated)"
        table.add_row(
            escape(item.name),
            _number(item.baseline_mean),
            _number(item.candidate_mean),
            _number(item.mean_delta, "{:+.3f}"),
            escape(interval),
            verdict,
        )
    out.print(table)
    _print_cases("Regressed cases", report.regressed_cases)
    _print_cases("Improved cases", report.improved_cases)
    for label, missing in (
        ("candidate", report.missing_in_candidate),
        ("baseline", report.missing_in_baseline),
    ):
        if missing:
            out.print(f"Missing in {label}: {escape(', '.join(missing))}", soft_wrap=True)
    cost = report.cost
    out.print(
        f"Cost: {_number(cost.baseline, '${:.6f}')} -> {_number(cost.candidate, '${:.6f}')}"
        f"{' (partial)' if report.cost_partial else ''}. Latency p95: "
        f"{_number(report.latency_p95_ms.baseline, '{:.0f} ms')} -> "
        f"{_number(report.latency_p95_ms.candidate, '{:.0f} ms')}.",
        soft_wrap=True,
    )
    if report.gate.failed:
        out.print("Gate FAILED: " + escape("; ".join(report.gate.reasons)), soft_wrap=True)
        out.print("Open the run links with 'agentlens serve' at http://localhost:8000")
    else:
        out.print("Gate passed.")


@app.command()
def compare(
    baseline: str = typer.Option(..., "--baseline", help="Experiment to compare against."),
    candidate: str = typer.Option(..., "--candidate", help="Experiment being checked."),
    tolerance: float = typer.Option(0.05, "--tolerance", help="Allowed score drop."),
    gate: str | None = typer.Option(
        None, "--gate", help="Comma separated evaluators that can fail the gate."
    ),
    fail_on_case_regression: int | None = typer.Option(
        None,
        "--fail-on-case-regression",
        help="Also fail when at least this many cases regressed.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Print machine readable output."),
) -> None:
    """Compare two experiments. Exits 1 when the candidate regressed."""
    with _exit_codes():
        from agentlens.compare import compare_experiments
        from agentlens.db import make_engine

        names = [n.strip() for n in gate.split(",") if n.strip()] if gate else None
        engine = make_engine(_require_database())
        report = compare_experiments(
            engine,
            baseline,
            candidate,
            tolerance=tolerance,
            gate=names,
            fail_on_case_regression=fail_on_case_regression,
        )
        if as_json:
            typer.echo(report.model_dump_json(indent=2))
        else:
            _print_comparison(report)
        raise typer.Exit(report.gate.exit_code)


@app.command()
def report(
    experiment: str = typer.Option(..., "--experiment", help="Experiment name."),
    fmt: ReportFormat = typer.Option(ReportFormat.MD, "--format", help="md or json."),
) -> None:
    """Print a summary of one experiment."""
    with _exit_codes():
        from agentlens.db import make_engine
        from agentlens.report import build_report, to_markdown

        data = build_report(make_engine(_require_database()), experiment)
        if fmt == ReportFormat.JSON:
            typer.echo(json.dumps(data, indent=2))
        else:
            typer.echo(to_markdown(data))


@app.command()
def serve(
    port: int = typer.Option(8000, "--port", min=1, max=65535, help="Port to listen on."),
) -> None:
    """Start the read-only API and the dashboard on 127.0.0.1."""
    with _exit_codes():
        import uvicorn

        from agentlens.api.app import create_app, find_dashboard

        dashboard = find_dashboard()
        typer.echo(f"Database: {config.db_path()}")
        if dashboard is None:
            typer.echo(
                "Dashboard build not found, serving the API only. Build it with: "
                "npm --prefix dashboard run build"
            )
        typer.echo(f"Open http://localhost:{port}")
        uvicorn.run(
            create_app(dashboard_dir=dashboard), host="127.0.0.1", port=port, log_level="warning"
        )


@datasets_app.command("validate")
def validate(path: Path = typer.Argument(..., help="JSONL dataset file.")) -> None:
    """Check a dataset file and print its hash."""
    with _exit_codes():
        from agentlens.datasets import load_dataset

        dataset = load_dataset(path)
        tags = sorted({tag for case in dataset.cases for tag in case.tags})
        typer.echo(f"OK: {len(dataset.cases)} cases in {path}")
        typer.echo(f"Hash: {dataset.hash}")
        typer.echo(f"Tags: {', '.join(tags) or 'none'}")


def main() -> None:
    """Console script entry point."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(errors="replace")
    app()


if __name__ == "__main__":
    main()
