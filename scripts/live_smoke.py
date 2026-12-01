"""Smoke test AgentLens against a real model: a few cases, a real agent and a real judge.

This calls your provider and can cost money. The key is read from the environment by the
provider package; this script never prints or stores it.

Usage: python scripts/live_smoke.py --model provider:model [--judge-model provider:model]

Exit codes: 0 every check passed, 1 a check failed, 2 configuration or connection problem.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import os
import re
import sqlite3
import statistics
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentlens import config
from agentlens.datasets import Dataset, dataset_hash, load_dataset
from agentlens.db import make_engine, session_scope
from agentlens.errors import UsageError
from agentlens.evaluators import (
    Contains,
    EvalContext,
    EvalStatus,
    Evaluator,
    ExactMatch,
    LLMJudge,
    MaxLatency,
    StepBudget,
    ToolArgsMatch,
    ToolCalled,
    TrajectoryMatch,
)
from agentlens.models import Case, SpanKind, SpanStatus
from agentlens.redact import redact_text
from agentlens.runner import ExperimentResult, RunOptions, arun_experiment, library_versions
from agentlens.store import (
    list_case_results,
    require_experiment,
    run_evaluations,
    run_spans,
)

REPORT = ROOT / "docs" / "live-smoke.md"
# One case per behaviour: knowledge base, paraphrase, order lookup, escalation, out of scope.
CASE_IDS = ["pw-reset-01", "refund-03", "order-01", "urgent-01", "scope-01"]
RUBRIC = "Is the answer accurate for the question, polite and complete?"
# provider: (package, name of the key variable or None for a local model)
PROVIDERS: dict[str, tuple[str, str | None]] = {
    "openai": ("langchain_openai", "OPENAI_API_KEY"),
    "anthropic": ("langchain_anthropic", "ANTHROPIC_API_KEY"),
    "groq": ("langchain_groq", "GROQ_API_KEY"),
    "ollama": ("langchain_ollama", None),
}
JUDGE_REPEATS = 5
# Seconds before the runner's first retry of a rate limited or failed call.
RETRY_DELAY = 5.0
RATE_LIMIT_HINT = "The provider's rate limit was reached. Wait, or choose another model."
# Account identifiers that providers put into error messages. The report may be published.
_ACCOUNT_ID = re.compile(r"\b(?:org|proj|user)[_-][A-Za-z0-9]{8,}")


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


def check_setup(spec: str) -> str | None:
    """Validate one ``provider:model`` value and return the name of its key variable."""
    provider, _, model = spec.partition(":")
    if provider not in PROVIDERS or not model.strip():
        raise UsageError(
            f"Model '{spec}' must look like provider:model with a provider from "
            f"{', '.join(PROVIDERS)}."
        )
    package, key_name = PROVIDERS[provider]
    if importlib.util.find_spec(package) is None:
        raise UsageError(f'Install the provider package: pip install -e ".[{provider}]"')
    if key_name and not os.environ.get(key_name):
        raise UsageError(f"Set the environment variable {key_name}, or use live.ps1.")
    return key_name


def scrub(text: str, secrets: list[str]) -> str:
    """Remove keys and account ids from text that is about to be printed or written."""
    for secret in secrets:
        text = text.replace(secret, "[REDACTED]")
    return redact_text(_ACCOUNT_ID.sub("[ACCOUNT]", text))


def explain(error: str | None) -> str:
    """A short form of an error, with advice when it is a rate limit."""
    if not error:
        return ""
    if "RateLimitError" in error or "rate_limit" in error:
        limit = re.search(r"on ([a-z ]+\([A-Z]+\))", error)
        return f"{RATE_LIMIT_HINT} ({limit.group(1)})" if limit else RATE_LIMIT_HINT
    return error[:200]


def smoke_dataset() -> Dataset:
    full = load_dataset(ROOT / "examples" / "support_agent" / "dataset.jsonl")
    by_id = {case.id: case for case in full.cases}
    cases = [by_id[case_id] for case_id in CASE_IDS]
    return Dataset(name="live-smoke", path=full.path, cases=cases, hash=dataset_hash(cases))


def preflight(secrets: list[str]) -> None:
    """One tiny call, so that a wrong key or model name is reported clearly."""
    from examples.support_agent.graph import default_model

    try:
        default_model().invoke("Reply with the word ready.")
    except Exception as exc:
        raise UsageError(
            scrub(f"The model could not be called: {type(exc).__name__}: {exc}", secrets)
        ) from exc


def judge_checks(judge: LLMJudge) -> list[Check]:
    """Does the judge separate a good answer from a bad one, and agree with itself?"""
    case = Case(id="judge-check", input={"question": "What is 2 + 2?"})

    problems: list[str] = []

    def grade(output: str) -> float | None:
        result = judge.run(EvalContext(case=case, output=output))
        if result.status == EvalStatus.OK:
            return result.raw_score
        problems.append(explain(result.reason))
        return None

    good = grade("2 + 2 equals 4. Happy to help!")
    bad = grade("Go away. It is 17.")
    repeats = [grade("It is 4.") for _ in range(JUDGE_REPEATS)]
    scored = [r for r in repeats if r is not None]
    spread = statistics.pstdev(scored) if len(scored) > 1 else None
    why = f". {problems[0]}" if problems else ""
    return [
        Check(
            "judge ranks a good answer above a bad one",
            good is not None and bad is not None and good > bad,
            f"good {good}, bad {bad}{why}",
        ),
        Check(
            "judge is self consistent (std at most 0.5)",
            len(scored) == JUDGE_REPEATS and spread is not None and spread <= 0.5,
            f"{len(scored)} of {JUDGE_REPEATS} scored {scored}, std "
            f"{'n/a' if spread is None else round(spread, 2)}{why}",
        ),
    ]


def inspect_runs(experiment: str, secrets: list[str]) -> tuple[list[dict[str, Any]], list[Check]]:
    """Read the stored experiment back and check that the traces are complete."""
    engine = make_engine()
    rows: list[dict[str, Any]] = []
    llm_total = llm_with_model = llm_answered = llm_with_tokens = judged = 0
    with session_scope(engine) as session:
        stored = require_experiment(session, experiment)
        for run in list_case_results(session, stored.id):
            spans = run_spans(session, run.id)
            llm = [s for s in spans if s.kind == SpanKind.LLM]
            llm_total += len(llm)
            llm_with_model += sum(bool(s.model) for s in llm)
            # A call that failed has no usage to report, so only answered calls count.
            answered = [s for s in llm if s.status == SpanStatus.OK]
            llm_answered += len(answered)
            llm_with_tokens += sum(
                s.prompt_tokens is not None and s.completion_tokens is not None for s in answered
            )
            evaluations = run_evaluations(session, run.id)
            judged += any(e.evaluator == "LLMJudge" and e.status == "ok" for e in evaluations)
            rows.append(
                {
                    "case": run.case_key,
                    "status": run.status,
                    "latency_ms": run.latency_ms,
                    "tokens": run.total_tokens,
                    "error": run.error,
                    "scores": {
                        e.evaluator: (e.status if e.score is None else f"{e.score:.2f}")
                        for e in evaluations
                    },
                    "judge_reason": next(
                        (e.reason for e in evaluations if e.evaluator == "LLMJudge"), None
                    ),
                }
            )
    engine.dispose()

    connection = sqlite3.connect(config.db_path())
    dump = "\n".join(connection.iterdump())
    connection.close()

    ok = sum(r["status"] == "ok" for r in rows)
    first_error = next((r["error"] for r in rows if r["error"]), None)
    why = f". {explain(first_error)}" if first_error else ""
    checks = [
        Check("every agent run finished", ok == len(rows), f"{ok} of {len(rows)}{why}"),
        Check(
            "model name recorded on every model call",
            llm_total > 0 and llm_with_model == llm_total,
            f"{llm_with_model} of {llm_total}",
        ),
        Check(
            "provider token counts recorded on every answered call",
            llm_answered > 0 and llm_with_tokens == llm_answered,
            f"{llm_with_tokens} of {llm_answered}",
        ),
        Check("judge scored every run", judged == len(rows), f"{judged} of {len(rows)}"),
        Check(
            "no API key in the database",
            not any(secret in dump for secret in secrets),
            f"searched for {len(secrets)} key value(s)",
        ),
    ]
    return rows, checks


def _cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render(
    result: ExperimentResult,
    models: tuple[str, str],
    rows: list[dict[str, Any]],
    checks: list[Check],
) -> str:
    evaluators = list(result.summary.evaluators)
    lines = [
        "# Live smoke test",
        "",
        "A few cases against a real model. Written by `python scripts/live_smoke.py`.",
        "",
        f"- Date: {datetime.now(UTC).date().isoformat()}",
        f"- Agent model: {models[0]}",
        f"- Judge model: {models[1]}",
        f"- Experiment: {result.name}",
        f"- Versions: {', '.join(f'{k} {v}' for k, v in library_versions().items())}",
        "",
        "## Checks",
        "",
        "| Check | Passed | Detail |",
        "|---|---|---|",
        *[f"| {c.name} | {'yes' if c.passed else 'NO'} | {_cell(c.detail)} |" for c in checks],
        "",
        "## Cases",
        "",
        "| Case | Status | Latency ms | Tokens | " + " | ".join(evaluators) + " |",
        "|---" * (4 + len(evaluators)) + "|",
    ]
    for row in rows:
        scores = " | ".join(row["scores"].get(name, "n/a") for name in evaluators)
        lines.append(
            f"| {row['case']} | {row['status']} | {row['latency_ms']} | {row['tokens']} | "
            f"{scores} |"
        )
    lines += ["", "## Judge reasons and errors", ""]
    for row in rows:
        lines.append(f"- {row['case']}: {_cell(row['error'] or row['judge_reason'])}")
    lines += [
        "",
        "## Reading this",
        "",
        "- Five cases show that the real path works, they do not measure model quality",
        "- Keyword scores can be low when a model rephrases the context, read the traces",
        "- The judge is still not calibrated against human labels",
        "- Judge calls are not part of the traced cost or token counts",
        "",
    ]
    return "\n".join(lines)


async def smoke(agent_model: str, judge_model: str, report: Path = REPORT) -> bool:
    """Run the smoke test and write the report. Returns True when every check passed."""
    key_names = {check_setup(agent_model), check_setup(judge_model)}
    secrets = [os.environ[name] for name in key_names if name]
    os.environ["AGENTLENS_AGENT_MODEL"] = agent_model
    os.environ[config.JUDGE_ENV] = judge_model

    preflight(secrets)
    # Imported after the model is configured, because the graph builds its model on creation.
    from examples.support_agent.graph import build_graph

    judge = LLMJudge(rubric=RUBRIC, scale=5)
    evaluators: list[Evaluator] = [
        Contains(),
        ExactMatch(),
        ToolCalled(threshold=1.0),
        ToolArgsMatch(threshold=1.0),
        TrajectoryMatch(),
        StepBudget(max_steps=2),
        MaxLatency(seconds=60),
        judge,
    ]
    name = f"live-{datetime.now(UTC):%Y%m%d-%H%M%S-%f}"
    result = await arun_experiment(
        build_graph(),
        smoke_dataset(),
        name,
        evaluators,
        # One run at a time keeps within small rate limits.
        options=RunOptions(concurrency=1, timeout=90, retry_delay=RETRY_DELAY),
        extra_config={"script": "scripts/live_smoke.py"},
    )
    rows, checks = inspect_runs(name, secrets)
    checks += judge_checks(judge)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        scrub(render(result, (agent_model, judge_model), rows, checks), secrets),
        encoding="utf-8",
        newline="\n",
    )
    for check in checks:
        print(f"{'PASS' if check.passed else 'FAIL'}  {check.name}: {scrub(check.detail, secrets)}")
    print(f"\nReport: {report}")
    print(f"Traces: run 'agentlens serve' and open the experiment {name}")
    return all(check.passed for check in checks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="agent model as provider:model")
    parser.add_argument("--judge-model", help="judge model, defaults to --model")
    parser.add_argument("--report", type=Path, default=REPORT, help="where to write the report")
    args = parser.parse_args(argv)
    try:
        passed = asyncio.run(smoke(args.model, args.judge_model or args.model, args.report))
    except UsageError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0 if passed else 1


if __name__ == "__main__":
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure:
        reconfigure(errors="replace")
    sys.exit(main())
