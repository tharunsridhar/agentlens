"""Corrupt good agent runs on purpose and count how many corruptions the evaluators catch.

Usage: python scripts/mutation_check.py
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentlens.datasets import load_dataset
from agentlens.evaluators import (
    Contains,
    EvalContext,
    EvalStatus,
    Evaluator,
    ExactMatch,
    JsonSchemaValid,
    MaxCost,
    MaxLatency,
    Regex,
    StepBudget,
    ToolArgsMatch,
    ToolCalled,
    TrajectoryMatch,
)
from agentlens.handler import AgentLensHandler
from agentlens.models import Case, SpanKind, new_id, summarize_usage
from agentlens.writer import MemorySink
from examples.support_agent.graph import app_improved

EVALUATORS: dict[str, Evaluator] = {
    e.name: e
    for e in (
        Contains(threshold=1.0),
        ExactMatch(),
        Regex(r"\S"),
        JsonSchemaValid(
            {"type": "object", "required": ["answer"], "properties": {"answer": {"type": "string"}}}
        ),
        ToolCalled(threshold=1.0),
        ToolArgsMatch(threshold=1.0),
        TrajectoryMatch(mode="strict"),
        StepBudget(max_steps=2),
        MaxLatency(seconds=5),
        MaxCost(usd=0.01),
    )
}


def clean_runs() -> list[EvalContext]:
    """Run the improved agent, which answers every case correctly."""
    contexts = []
    for case in load_dataset(ROOT / "examples" / "support_agent" / "dataset.jsonl").cases:
        handler = AgentLensHandler(sink=MemorySink(), case_result_id=new_id())
        output = app_improved.invoke(case.input, config={"callbacks": [handler]})["output"]
        usage = summarize_usage(handler.spans)
        contexts.append(
            EvalContext(
                case=case,
                output=output,
                spans=handler.spans,
                latency_ms=20,
                cost=usage.total_cost,
            )
        )
    return contexts


def json_runs() -> list[EvalContext]:
    """Structured replies, so that the JSON and regex evaluators have something to check."""
    return [
        EvalContext(
            case=Case(id=f"json-{i}", input={}, expected={}),
            output=json.dumps({"answer": f"value {i}"}),
        )
        for i in range(30)
    ]


def _tool_spans(ctx: EvalContext) -> list[int]:
    found = [i for i, s in enumerate(ctx.spans) if s.kind == SpanKind.TOOL]
    return sorted(found, key=lambda i: ctx.spans[i].started_at)


def mutations(ctx: EvalContext, rng: random.Random) -> Iterator[tuple[str, str, EvalContext]]:
    """Yield (mutation, evaluator that must notice, mutated context)."""
    expected = ctx.expected
    for word in expected.get("contains", []):
        cut = re.sub(re.escape(word), "", ctx.output_text, flags=re.IGNORECASE)
        yield "drop keyword", "Contains", ctx.model_copy(update={"output": cut})
    if "output" in expected:
        text = ctx.output_text
        position = rng.randrange(len(text))
        changed = text[:position] + "#" + text[position + 1 :]
        yield "change one character", "ExactMatch", ctx.model_copy(update={"output": changed})
    tools = _tool_spans(ctx)
    for index in tools:
        missing = [s for i, s in enumerate(ctx.spans) if i != index]
        if "tools" in expected:
            yield "remove tool call", "ToolCalled", ctx.model_copy(update={"spans": missing})
        if "trajectory" in expected:
            yield "remove tool call", "TrajectoryMatch", ctx.model_copy(update={"spans": missing})
        if "tool_calls" in expected:
            spans = [s.model_copy(deep=True) for s in ctx.spans]
            spans[index].input = {key: "wrong" for key in spans[index].input}
            yield "wrong argument", "ToolArgsMatch", ctx.model_copy(update={"spans": spans})
    if len(tools) >= 2 and "trajectory" in expected:
        spans = [s.model_copy() for s in ctx.spans]
        first, second = spans[tools[0]], spans[tools[1]]
        first.started_at, second.started_at = second.started_at, first.started_at
        yield "swap tool order", "TrajectoryMatch", ctx.model_copy(update={"spans": spans})
    if tools and "trajectory" in expected:
        extra = ctx.spans[tools[-1]].model_copy(update={"id": new_id()})
        yield (
            "extra tool call",
            "TrajectoryMatch",
            ctx.model_copy(update={"spans": [*ctx.spans, extra]}),
        )
    llm = [s for s in ctx.spans if s.kind == SpanKind.LLM]
    if llm:
        loop = [llm[0].model_copy(update={"id": new_id()}) for _ in range(18)]
        yield "llm loop", "StepBudget", ctx.model_copy(update={"spans": [*ctx.spans, *loop]})
    yield "slow run", "MaxLatency", ctx.model_copy(update={"latency_ms": 5001})
    if ctx.cost is not None:
        yield "expensive run", "MaxCost", ctx.model_copy(update={"cost": 0.0101})


def json_mutations(ctx: EvalContext) -> Iterator[tuple[str, str, EvalContext]]:
    text = ctx.output_text
    for label, broken in (
        ("truncated json", text[:-2]),
        ("missing key", json.dumps({"reply": "x"})),
        ("wrong type", json.dumps({"answer": 7})),
        ("prose instead of json", "Sure, the answer is 4."),
    ):
        yield label, "JsonSchemaValid", ctx.model_copy(update={"output": broken})
    yield "empty reply", "Regex", ctx.model_copy(update={"output": "   "})


def measure() -> dict[str, object]:
    """Return catch and false alarm counts per evaluator."""
    rng = random.Random(0)
    caught: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    alarms = [0, 0]
    missed: list[str] = []

    def check_clean(ctx: EvalContext, names: list[str]) -> None:
        for name in names:
            result = EVALUATORS[name].run(ctx)
            if result.status == EvalStatus.OK:
                alarms[1] += 1
                alarms[0] += result.passed is False

    def check_mutated(label: str, name: str, ctx: EvalContext) -> None:
        result = EVALUATORS[name].run(ctx)
        caught[name][1] += 1
        if result.passed is False:
            caught[name][0] += 1
        else:
            missed.append(f"{ctx.case.id}: {label} not caught by {name}")

    for ctx in clean_runs():
        check_clean(ctx, [n for n in EVALUATORS if n not in ("JsonSchemaValid",)])
        for label, name, mutated in mutations(ctx, rng):
            check_mutated(label, name, mutated)
    for ctx in json_runs():
        check_clean(ctx, ["JsonSchemaValid", "Regex"])
        for label, name, mutated in json_mutations(ctx):
            check_mutated(label, name, mutated)

    total_caught = sum(c for c, _ in caught.values())
    total = sum(t for _, t in caught.values())
    return {
        "per_evaluator": {n: {"caught": c, "total": t} for n, (c, t) in sorted(caught.items())},
        "caught": total_caught,
        "total": total,
        "catch_rate": total_caught / total,
        "false_alarms": alarms[0],
        "clean_checks": alarms[1],
        "false_alarm_rate": alarms[0] / alarms[1],
        "missed": missed,
    }


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
