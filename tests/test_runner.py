"""Runner tests R-001 to R-007, security tests S-001 and S-002, and a hand-computed experiment."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, select

from agentlens.datasets import Dataset, dataset_hash
from agentlens.db import (
    CaseResultRow,
    EvaluationRow,
    ExperimentRow,
    SpanRow,
    load_json,
    session_scope,
)
from agentlens.errors import UsageError
from agentlens.evaluators import Contains, EvalContext, MaxCost, evaluator
from agentlens.loading import load_agent
from agentlens.models import Case, ExperimentStatus
from agentlens.runner import RunOptions, arun_experiment, extract_output, is_transient
from agentlens.testing import FakeChatModel

SECRET = "sk-proj-abcdefghijklmnopqrstuvwxyz0123456789"


def make_dataset(*cases: Case) -> Dataset:
    return Dataset(
        name="mini", path=Path("mini.jsonl"), cases=list(cases), hash=dataset_hash(list(cases))
    )


def numbered(count: int, expected: dict[str, Any] | None = None) -> Dataset:
    return make_dataset(
        *[
            Case(id=f"c{i:02d}", input={"n": i}, expected=expected or {"contains": ["done"]})
            for i in range(count)
        ]
    )


class Agent:
    """An async agent with scripted behaviour that counts how many runs overlap."""

    def __init__(self, behaviour: Any = None, delay: float = 0.0) -> None:
        self.behaviour = behaviour
        self.delay = delay
        self.in_flight = 0
        self.peak = 0
        self.calls = 0

    async def ainvoke(self, payload: dict[str, Any], config: Any = None) -> Any:
        self.in_flight += 1
        self.calls += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
            if self.behaviour:
                return await self.behaviour(payload)
            return {"output": "done"}
        finally:
            self.in_flight -= 1


async def test_r001_concurrency_is_capped(db_file: Path) -> None:
    agent = Agent(delay=0.02)
    result = await arun_experiment(
        agent, numbered(10), "r1", [Contains()], options=RunOptions(concurrency=4)
    )
    assert result.status == ExperimentStatus.COMPLETED
    assert result.summary.total_runs == 10
    assert agent.peak == 4


async def test_r002_timeout_does_not_affect_other_cases(engine: Engine) -> None:
    async def slow_on_one(payload: dict[str, Any]) -> Any:
        if payload["n"] == 1:
            await asyncio.sleep(5)
        return {"output": "done"}

    result = await arun_experiment(
        Agent(slow_on_one), numbered(3), "r2", [Contains()], options=RunOptions(timeout=0.2)
    )
    assert result.summary.timeout_runs == 1
    assert result.summary.ok_runs == 2
    assert result.summary.evaluators["Contains"].pass_rate == pytest.approx(2 / 3)
    with session_scope(engine) as session:
        row = session.scalar(select(CaseResultRow).where(CaseResultRow.case_key == "c01"))
        assert row is not None and row.status == "timeout"
        evaluation = session.scalar(
            select(EvaluationRow).where(EvaluationRow.case_result_id == row.id)
        )
        assert evaluation is not None
        assert (evaluation.status, evaluation.reason) == ("skipped", "run failed")


async def test_agent_raising_timeout_error_is_an_error_not_a_timeout() -> None:
    async def raises(_: dict[str, Any]) -> Any:
        raise TimeoutError("upstream gave up")

    result = await arun_experiment(
        Agent(raises), numbered(1), "own-timeout", [Contains()], options=RunOptions(retries=0)
    )
    assert (result.summary.error_runs, result.summary.timeout_runs) == (1, 0)


async def test_r003_transient_error_is_retried(engine: Engine) -> None:
    model = FakeChatModel(responses=["done"], errors=[ConnectionError("reset")])

    async def call_model(_: dict[str, Any]) -> Any:
        return {"output": "done"}

    class ModelAgent:
        async def ainvoke(self, payload: dict[str, Any], config: Any = None) -> Any:
            reply = await model.ainvoke("hi", config=config)
            return {"output": reply.content}

    result = await arun_experiment(
        ModelAgent(),
        numbered(1),
        "r3",
        [Contains()],
        options=RunOptions(retry_delay=0),
    )
    assert result.summary.ok_runs == 1
    assert model.calls == 2
    with session_scope(engine) as session:
        root = session.scalar(select(SpanRow).where(SpanRow.parent_span_id.is_(None)))
        assert root is not None and load_json(root.attributes_json)["attempts"] == 2


async def test_permanent_error_is_not_retried() -> None:
    async def broken(_: dict[str, Any]) -> Any:
        raise ValueError("bad input")

    agent = Agent(broken)
    result = await arun_experiment(agent, numbered(1), "perm", [Contains()])
    assert agent.calls == 1
    assert result.summary.error_runs == 1


def test_transient_classification() -> None:
    class RateLimitError(Exception):
        pass

    class HttpError(Exception):
        status_code = 503

    assert is_transient(RateLimitError())
    assert is_transient(HttpError())
    assert not is_transient(ValueError())


async def test_r004_trials_are_numbered(engine: Engine) -> None:
    result = await arun_experiment(
        Agent(), numbered(2), "r4", [Contains()], options=RunOptions(trials=3)
    )
    assert result.summary.total_runs == 6
    with session_scope(engine) as session:
        rows = session.scalars(select(CaseResultRow).where(CaseResultRow.case_key == "c00"))
        assert sorted(r.trial_idx for r in rows) == [0, 1, 2]


async def test_r005_cancel_marks_interrupted_and_keeps_results(engine: Engine) -> None:
    async def second_hangs(payload: dict[str, Any]) -> Any:
        if payload["n"] > 0:
            await asyncio.sleep(30)
        return {"output": "done"}

    task = asyncio.create_task(
        arun_experiment(
            Agent(second_hangs),
            numbered(3),
            "r5",
            [Contains()],
            options=RunOptions(concurrency=1),
        )
    )
    await asyncio.sleep(0.5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with session_scope(engine) as session:
        experiment = session.scalar(select(ExperimentRow))
        assert experiment is not None and experiment.status == "interrupted"
        assert len(list(session.scalars(select(CaseResultRow)))) == 1


async def test_r006_reproducibility_snapshot(engine: Engine) -> None:
    dataset = numbered(1)
    await arun_experiment(Agent(), dataset, "r6", [Contains()], extra_config={"agent": "x.py:app"})
    with session_scope(engine) as session:
        row = session.scalar(select(ExperimentRow))
        assert row is not None
        snapshot = load_json(row.config_json)
        assert row.dataset_hash == dataset.hash
        assert snapshot["agent"] == "x.py:app"
        assert snapshot["evaluators"][0]["name"] == "Contains"
        assert {"python", "langgraph", "agentlens"} <= set(load_json(row.versions_json))


@pytest.mark.parametrize(
    "spec", ["nowhere.py:app", "no_such_module:app", "agentlens.config:missing", "justtext"]
)
def test_r007_bad_agent_path(spec: str) -> None:
    with pytest.raises(UsageError):
        load_agent(spec)


async def test_duplicate_name_needs_overwrite(engine: Engine) -> None:
    await arun_experiment(Agent(), numbered(2), "dup", [Contains()])
    with pytest.raises(UsageError, match="already exists"):
        await arun_experiment(Agent(), numbered(1), "dup", [Contains()])
    await arun_experiment(
        Agent(), numbered(1), "dup", [Contains()], options=RunOptions(overwrite=True)
    )
    with session_scope(engine) as session:
        assert len(list(session.scalars(select(CaseResultRow)))) == 1
        assert len(list(session.scalars(select(EvaluationRow)))) == 1


async def test_unusable_evaluator_stops_before_any_case() -> None:
    from agentlens.evaluators import LLMJudge

    agent = Agent()
    with pytest.raises(UsageError, match="AGENTLENS_JUDGE_MODEL"):
        await arun_experiment(agent, numbered(2), "nojudge", [LLMJudge(rubric="good?")])
    assert agent.calls == 0


@pytest.mark.parametrize("name", ["", "a/b", "   "])
async def test_bad_experiment_name(name: str) -> None:
    with pytest.raises(UsageError):
        await arun_experiment(Agent(), numbered(1), name, [Contains()])


@pytest.mark.parametrize(
    "options",
    [RunOptions(trials=0), RunOptions(concurrency=0), RunOptions(timeout=0)],
)
async def test_bad_options(options: RunOptions) -> None:
    with pytest.raises(UsageError):
        await arun_experiment(Agent(), numbered(1), "bad", [Contains()], options=options)


async def test_duplicate_evaluator_names_are_rejected() -> None:
    with pytest.raises(UsageError, match="unique"):
        await arun_experiment(Agent(), numbered(1), "twice", [Contains(), Contains()])


async def test_failing_evaluator_does_not_stop_others() -> None:
    @evaluator(name="Boom")
    def boom(_: EvalContext) -> float:
        raise RuntimeError("kaput")

    result = await arun_experiment(Agent(), numbered(2), "boom", [boom, Contains()])
    assert result.summary.evaluators["Boom"].errors == 2
    assert result.summary.evaluators["Contains"].pass_rate == 1.0


async def test_sync_only_agent() -> None:
    class SyncAgent:
        def invoke(self, payload: Any, config: Any = None) -> Any:
            return {"output": "done"}

    result = await arun_experiment(SyncAgent(), numbered(2), "sync", [Contains()])
    assert result.summary.ok_runs == 2


async def test_unknown_price_gives_partial_cost() -> None:
    model = FakeChatModel(model_name="fake-unpriced", responses=["done"])

    class ModelAgent:
        async def ainvoke(self, payload: Any, config: Any = None) -> Any:
            reply = await model.ainvoke("hi", config=config)
            return {"output": reply.content}

    result = await arun_experiment(ModelAgent(), numbered(1), "unpriced", [MaxCost(usd=1.0)])
    assert result.summary.total_cost is None
    assert result.summary.cost_partial is True
    assert result.summary.evaluators["MaxCost"].pass_rate is None or (
        result.summary.evaluators["MaxCost"].cases_applicable == 0
    )


async def test_hand_computed_mini_experiment() -> None:
    # c-a: both keywords, score 1.0, pass
    # c-b: one of two keywords, score 0.5, passes at threshold 0.5
    # c-c: none, score 0.0, fail
    # c-d: agent raises, no score, fail
    # pass rate = 2/4 = 0.5; mean over scored cases = (1.0 + 0.5 + 0.0) / 3 = 0.5
    replies = {"c-a": "red blue", "c-b": "red", "c-c": "green"}

    async def scripted(payload: dict[str, Any]) -> Any:
        if payload["id"] == "c-d":
            raise ValueError("no reply")
        return {"output": replies[payload["id"]]}

    cases = [
        Case(id=key, input={"id": key}, expected={"contains": ["red", "blue"]})
        for key in ("c-a", "c-b", "c-c", "c-d")
    ]
    result = await arun_experiment(Agent(scripted), make_dataset(*cases), "hand", [Contains()])
    item = result.summary.evaluators["Contains"]
    assert item.pass_rate == pytest.approx(0.5)
    assert item.mean_score == pytest.approx(0.5)
    assert (item.cases_passed, item.cases_applicable) == (2, 4)
    assert result.summary.error_runs == 1


async def test_s001_secrets_never_reach_the_database(db_file: Path) -> None:
    model = FakeChatModel(responses=[f"your key is {SECRET} done"])

    class LeakyAgent:
        async def ainvoke(self, payload: Any, config: Any = None) -> Any:
            reply = await model.ainvoke(f"use {SECRET}", config=config)
            if payload["n"] == 1:
                raise ValueError(f"rejected key {SECRET}")
            return {"output": reply.content}

    dataset = make_dataset(
        *[
            Case(id=f"s{n}", input={"n": n, "key": SECRET}, expected={"contains": [SECRET]})
            for n in range(2)
        ]
    )
    await arun_experiment(LeakyAgent(), dataset, "secrets", [Contains()])
    connection = sqlite3.connect(db_file)
    dump = "\n".join(connection.iterdump())
    connection.close()
    assert SECRET not in dump


async def test_s002_hostile_strings_are_stored_safely(engine: Engine) -> None:
    hostile = "x'); DROP TABLE case_result;--"
    dataset = make_dataset(
        Case(id=hostile, input={"q": hostile}, expected={"contains": ["done"]}, tags=[hostile])
    )
    await arun_experiment(Agent(), dataset, hostile, [Contains()])
    with session_scope(engine) as session:
        row = session.scalar(select(CaseResultRow))
        assert row is not None and row.case_key == hostile
        assert load_json(row.tags_json) == [hostile]


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"output": "a"}, "a"),
        ({"messages": [{"content": "b"}]}, "b"),
        ({"other": 1}, {"other": 1}),
        ("plain", "plain"),
    ],
)
def test_extract_output(result: Any, expected: Any) -> None:
    assert extract_output(result) == expected


def test_extract_output_from_messages() -> None:
    from langchain_core.messages import AIMessage

    message = AIMessage(content=[{"type": "text", "text": "hi "}, "there"])
    assert extract_output({"messages": [message]}) == "hi there"
    assert extract_output(AIMessage(content="yo")) == "yo"
    assert extract_output({"answer": "k"}, "answer") == "k"
