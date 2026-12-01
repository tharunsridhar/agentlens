"""Evaluators for the support agent.

``LLMJudge`` is added only when ``AGENTLENS_JUDGE_MODEL`` is set, so the default run needs
no API key.
"""

from __future__ import annotations

from agentlens import config
from agentlens.evaluators import (
    Contains,
    EvalContext,
    Evaluator,
    ExactMatch,
    LLMJudge,
    MaxCost,
    MaxLatency,
    StepBudget,
    ToolArgsMatch,
    ToolCalled,
    TrajectoryMatch,
    evaluator,
)


@evaluator(name="AnswersSomething")
def answers_something(ctx: EvalContext) -> bool:
    """A custom check written as a plain function: the reply must not be empty."""
    return bool(ctx.output_text.strip())


EVALUATORS: list[Evaluator] = [
    # threshold=1.0: every keyword and every tool must be there for a case to pass.
    Contains(threshold=1.0),
    ExactMatch(),
    ToolCalled(threshold=1.0),
    ToolArgsMatch(threshold=1.0),
    TrajectoryMatch(mode="subsequence"),
    StepBudget(max_steps=2),
    MaxLatency(seconds=8),
    MaxCost(usd=0.01),
    answers_something,
]

if config.judge_model_spec():
    EVALUATORS.append(
        LLMJudge(
            rubric="Is the answer accurate for the question, polite and complete?",
            scale=5,
        )
    )
