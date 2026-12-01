"""Measure how trustworthy the comparison is, using agents with a known error rate.

A noisy agent loses each expected keyword with probability ``p``, so the true score is
``1 - p`` and the true difference between two agents is known. Every comparison goes
through the real runner, database and compare service.

Usage: python scripts/reliability_check.py [--repeats 20]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentlens.compare import bootstrap_ci, compare_experiments
from agentlens.datasets import Dataset, dataset_hash, load_dataset
from agentlens.db import make_engine
from agentlens.evaluators import Contains
from agentlens.models import Case
from agentlens.pricing import register_price
from agentlens.runner import RunOptions, arun_experiment
from agentlens.testing import FakeChatModel
from examples.support_agent.evaluators import EVALUATORS
from examples.support_agent.graph import app

WORDS = ["alpha", "bravo", "charlie", "delta"]
CASES = 30
TRIALS = 3
BASE_ERROR = 0.10
VARIANTS = {
    "A/A (no change)": 0.10,
    "small degradation": 0.20,
    "big degradation": 0.60,
    "improvement": 0.0,
}


def noise_dataset() -> Dataset:
    cases = [
        Case(id=f"case-{i:02d}", input={"id": f"case-{i:02d}"}, expected={"contains": WORDS})
        for i in range(CASES)
    ]
    return Dataset(name="noise", path=Path("noise"), cases=cases, hash=dataset_hash(cases))


class NoisyAgent:
    """Answers with each keyword missing with probability ``error``."""

    def __init__(self, error: float, seed: str, model: str = "fake-model") -> None:
        self.error = error
        self.seed = seed
        self.seen: Counter[str] = Counter()
        self.model = FakeChatModel(model_name=model, responses=["ok"])

    async def ainvoke(self, payload: dict[str, Any], config: Any = None) -> Any:
        key = payload["id"]
        rng = random.Random(f"{self.seed}/{key}/{self.seen[key]}")
        self.seen[key] += 1
        await self.model.ainvoke(f"question {key}", config=config)
        return {"output": " ".join(w for w in WORDS if rng.random() >= self.error)}


async def comparisons(db: Path, repeats: int) -> dict[str, dict[str, float]]:
    dataset = noise_dataset()
    options = RunOptions(trials=TRIALS, concurrency=4)
    engine = make_engine(db)
    outcome = {name: {"flagged": 0, "improved": 0, "mean_delta": 0.0} for name in VARIANTS}
    for repeat in range(repeats):
        await arun_experiment(
            NoisyAgent(BASE_ERROR, f"base-{repeat}"),
            dataset,
            f"base-{repeat}",
            [Contains()],
            options=options,
            db_path=db,
        )
        for index, (variant, error) in enumerate(VARIANTS.items()):
            name = f"v{index}-{repeat}"
            await arun_experiment(
                NoisyAgent(error, name),
                dataset,
                name,
                [Contains()],
                options=options,
                db_path=db,
            )
            report = compare_experiments(engine, f"base-{repeat}", name)
            outcome[variant]["flagged"] += report.gate.failed
            outcome[variant]["improved"] += report.evaluators[0].improved
            outcome[variant]["mean_delta"] += report.evaluators[0].mean_delta or 0.0
    engine.dispose()
    return {
        variant: {
            "true_delta": round(BASE_ERROR - VARIANTS[variant], 3),
            "mean_measured_delta": round(values["mean_delta"] / repeats, 4),
            "flagged_rate": values["flagged"] / repeats,
            "improved_rate": values["improved"] / repeats,
        }
        for variant, values in outcome.items()
    }


async def cost_only(db: Path) -> dict[str, Any]:
    register_price("fake-cheap", 0.0001, 0.0002)
    dataset = noise_dataset()
    for name, model in (("expensive", "fake-model"), ("cheap", "fake-cheap")):
        await arun_experiment(
            NoisyAgent(BASE_ERROR, "same", model),
            dataset,
            name,
            [Contains()],
            db_path=db,
        )
    engine = make_engine(db)
    report = compare_experiments(engine, "expensive", "cheap")
    engine.dispose()
    return {
        "quality_delta": report.evaluators[0].mean_delta,
        "flagged": report.gate.failed,
        "baseline_cost": report.cost.baseline,
        "candidate_cost": report.cost.candidate,
    }


def ci_coverage(simulations: int = 1000) -> dict[str, float]:
    """Share of 95% intervals that contain the true mean difference."""
    results = {}
    for label, candidate_error in (("no difference", 0.10), ("difference of -0.10", 0.20)):
        truth = BASE_ERROR - candidate_error
        covered = 0
        for simulation in range(simulations):
            rng = random.Random(f"coverage/{label}/{simulation}")

            def score(error: float, rng: random.Random = rng) -> float:
                draws = len(WORDS) * TRIALS
                return sum(rng.random() >= error for _ in range(draws)) / draws

            deltas = [score(candidate_error) - score(BASE_ERROR) for _ in range(CASES)]
            low, high = bootstrap_ci(deltas)
            covered += low - 1e-9 <= truth <= high + 1e-9
        results[label] = covered / simulations
    return results


async def eval_runtime(db: Path) -> dict[str, float]:
    dataset = load_dataset(ROOT / "examples" / "support_agent" / "dataset.jsonl")
    started = time.perf_counter()
    result = await arun_experiment(
        app, dataset, "runtime", EVALUATORS, options=RunOptions(trials=3), db_path=db
    )
    elapsed = time.perf_counter() - started
    return {
        "runs": result.summary.total_runs,
        "seconds": round(elapsed, 2),
        "runs_per_second": round(result.summary.total_runs / elapsed, 1),
    }


async def measure(repeats: int = 20, simulations: int = 1000) -> dict[str, Any]:
    """Run every reliability measurement in a temporary database."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        started = time.perf_counter()
        result: dict[str, Any] = {
            "repeats": repeats,
            "cases": CASES,
            "trials": TRIALS,
            "variants": await comparisons(Path(folder) / "noise.db", repeats),
            "cost_only": await cost_only(Path(folder) / "cost.db"),
            "ci_coverage": ci_coverage(simulations),
            "eval_runtime": await eval_runtime(Path(folder) / "runtime.db"),
        }
        result["seconds"] = round(time.perf_counter() - started, 1)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=20)
    arguments = parser.parse_args()
    print(json.dumps(asyncio.run(measure(arguments.repeats)), indent=2))
