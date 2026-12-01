"""Measure AgentLens itself and write docs/evaluation-report.md.

Runs the mutation check, the comparison reliability check and the overhead benchmark, then
renders one report. Takes a few minutes. Everything uses the offline fake model.

Usage: python scripts/evaluation_report.py
"""

from __future__ import annotations

import asyncio
import json
import platform
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentlens.runner import library_versions
from examples.support_agent.evaluators import EVALUATORS
from scripts import mutation_check, reliability_check

REPORT = ROOT / "docs" / "evaluation-report.md"
RAW = ROOT / "docs" / "evaluation-results.json"


def overhead() -> str:
    """Output of the benchmark script."""
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "benchmark_overhead.py")],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    return done.stdout.strip()


def _machine() -> str:
    """The OS name. Python 3.11 reports Windows 11 as Windows 10, so check the build."""
    if platform.system() == "Windows" and int(platform.version().split(".")[-1]) >= 22000:
        return "Windows 11"
    return f"{platform.system()} {platform.release()}"


def _row(*cells: object) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _verdict(passed: bool) -> str:
    return "yes" if passed else "no"


def render(mutation: dict[str, Any], reliability: dict[str, Any], bench: str) -> str:
    variants = reliability["variants"]
    aa = variants["A/A (no change)"]["flagged_rate"]
    big = variants["big degradation"]["flagged_rate"]
    lines = [
        "# Evaluation report",
        "",
        "How well AgentLens itself works. All numbers come from "
        "`python scripts/evaluation_report.py`.",
        "",
        "## Setup",
        "",
        f"- Date: {date.today().isoformat()}",
        f"- Machine: {_machine()}, one developer laptop",
        f"- Versions: {', '.join(f'{k} {v}' for k, v in library_versions().items())}",
        "- Model: the offline fake model. No result here says anything about a real LLM",
        "",
        "## Scorecard",
        "",
        _row("Area", "Metric", "Target", "Result", "Pass"),
        _row("---", "---", "---", "---", "---"),
        _row(
            "Evaluators",
            "Injected faults caught",
            "at least 95%",
            f"{mutation['caught']}/{mutation['total']} ({mutation['catch_rate']:.1%})",
            _verdict(mutation["catch_rate"] >= 0.95),
        ),
        _row(
            "Evaluators",
            "False alarms on clean runs",
            "at most 2%",
            f"{mutation['false_alarms']}/{mutation['clean_checks']}",
            _verdict(mutation["false_alarm_rate"] <= 0.02),
        ),
        _row("Compare", "A/A false positives", "at most 5%", f"{aa:.0%}", _verdict(aa <= 0.05)),
        _row(
            "Compare",
            "Big degradation detected",
            "at least 95%",
            f"{big:.0%}",
            _verdict(big >= 0.95),
        ),
        _row(
            "Judge",
            "Agreement with human labels",
            "kappa at least 0.6",
            "not measured",
            "open",
        ),
        "",
        "Tracing overhead, throughput and storage are in the benchmark section below.",
        "",
        "## Fault injection",
        "",
        "Correct runs of the sample agent were corrupted on purpose: keywords removed, tool "
        "calls dropped, reordered or given wrong arguments, loops added, budgets exceeded and "
        "structured replies broken.",
        "",
        _row("Evaluator", "Caught", "Injected"),
        _row("---", "---", "---"),
        *[
            _row(name, counts["caught"], counts["total"])
            for name, counts in mutation["per_evaluator"].items()
        ],
        "",
        "## Comparison reliability",
        "",
        f"A noisy agent loses each expected keyword with a known probability. "
        f"{reliability['repeats']} comparisons per variant, {reliability['cases']} cases, "
        f"{reliability['trials']} trials each, tolerance 0.05.",
        "",
        _row("Variant", "True delta", "Mean measured delta", "Gate failed", "Marked improved"),
        _row("---", "---", "---", "---", "---"),
        *[
            _row(
                name,
                f"{v['true_delta']:+.2f}",
                f"{v['mean_measured_delta']:+.4f}",
                f"{v['flagged_rate']:.0%}",
                f"{v['improved_rate']:.0%}",
            )
            for name, v in variants.items()
        ],
        "",
        "Share of 95% bootstrap intervals that contain the true difference:",
        "",
        *[f"- {name}: {value:.1%}" for name, value in reliability["ci_coverage"].items()],
        "",
        f"- Cost-only change: quality delta {reliability['cost_only']['quality_delta']:+.3f}, "
        f"cost ${reliability['cost_only']['baseline_cost']:.6f} to "
        f"${reliability['cost_only']['candidate_cost']:.6f}, gate "
        f"{'failed' if reliability['cost_only']['flagged'] else 'passed'}",
        f"- Eval runtime: {reliability['eval_runtime']['runs']} runs of the sample agent with "
        f"{len(EVALUATORS)} evaluators in "
        f"{reliability['eval_runtime']['seconds']} s",
        "",
        "## Tracing benchmark",
        "",
        "```text",
        bench,
        "```",
        "",
        "## Threats to validity",
        "",
        "- Injected faults and synthetic noise are easier to detect than real regressions",
        "- The noise model drops keywords independently; real model errors cluster by case",
        "- Small datasets give wide intervals; with fewer than 10 cases the interval is not used",
        "- The LLM judge has not been calibrated against human labels",
        "- Judge scores depend on the judge model and rubric, so compare only like with like",
        "- Timings come from one Windows laptop and vary between runs",
        "- Nothing here shows that the results carry over to other agent frameworks",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    mutation = mutation_check.measure()
    reliability = asyncio.run(reliability_check.measure(repeats=20, simulations=1000))
    bench = overhead()
    RAW.write_text(
        json.dumps({"mutation": mutation, "reliability": reliability}, indent=2) + "\n",
        encoding="utf-8",
    )
    REPORT.write_text(render(mutation, reliability, bench), encoding="utf-8", newline="\n")
    print(f"Wrote {REPORT} and {RAW}")


if __name__ == "__main__":
    main()
