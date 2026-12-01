"""Smoke test of the judge against a real model. Costs money, so it is opt-in.

Run with AGENTLENS_LIVE=1 and AGENTLENS_JUDGE_MODEL=provider:model.
"""

from __future__ import annotations

import os

import pytest

from agentlens.evaluators import EvalContext, EvalStatus, LLMJudge
from agentlens.models import Case

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("AGENTLENS_LIVE") != "1", reason="set AGENTLENS_LIVE=1 to run"
    ),
]


def test_real_judge_ranks_a_good_answer_above_a_bad_one() -> None:
    check = LLMJudge("Does the answer correctly and politely answer the question?")
    check.prepare()
    case = Case(id="live-1", input={"question": "What is 2 + 2?"})

    good = check.run(EvalContext(case=case, output="2 + 2 equals 4. Happy to help!"))
    bad = check.run(EvalContext(case=case, output="Go away. It is 17."))

    assert good.status == EvalStatus.OK, good.reason
    assert bad.status == EvalStatus.OK, bad.reason
    assert good.score is not None and bad.score is not None
    assert good.score > bad.score
