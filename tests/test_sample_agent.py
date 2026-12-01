"""The sample agent: span tree matches the graph, variants behave as designed."""

from __future__ import annotations

from agentlens.datasets import Dataset
from agentlens.handler import AgentLensHandler
from agentlens.models import SpanKind
from agentlens.writer import MemorySink
from examples.support_agent.graph import app, parse_route

QUESTION = {"question": "Where is order A1001?"}


def test_sample_agent_answers_offline() -> None:
    assert "shipped" in app.invoke(QUESTION)["output"]


def test_span_tree_matches_the_graph() -> None:
    handler = AgentLensHandler(sink=MemorySink(), case_result_id="run-1")
    app.invoke(QUESTION, config={"callbacks": [handler]})
    spans = handler.spans
    by_id = {s.id: s for s in spans}
    roots = [s for s in spans if s.parent_span_id is None]
    assert [r.kind for r in roots] == [SpanKind.CHAIN]

    ordered = sorted(spans, key=lambda s: s.started_at)
    edges = [
        (by_id[s.parent_span_id].name, s.kind.value, s.name) for s in ordered if s.parent_span_id
    ]
    root = roots[0].name
    assert edges == [
        (root, "node", "router"),
        ("router", "llm", "FakeChatModel"),
        (root, "node", "retrieve"),
        ("retrieve", "tool", "get_order_status"),
        (root, "node", "answer"),
        ("answer", "llm", "FakeChatModel"),
    ]
    assert all(s.ended_at is not None for s in spans)
    llm = [s for s in spans if s.kind == SpanKind.LLM]
    assert all(s.model == "fake-model" and s.cost and s.prompt_tokens for s in llm)


async def test_async_tree_is_the_same() -> None:
    def shape(handler: AgentLensHandler) -> list[tuple[str, str]]:
        return sorted((s.kind.value, s.name) for s in handler.spans)

    sync = AgentLensHandler(sink=MemorySink(), case_result_id="a")
    app.invoke(QUESTION, config={"callbacks": [sync]})
    concurrent = AgentLensHandler(sink=MemorySink(), case_result_id="b")
    await app.ainvoke(QUESTION, config={"callbacks": [concurrent]})
    assert shape(sync) == shape(concurrent)


def test_dataset_has_thirty_tagged_cases(support_dataset: Dataset) -> None:
    assert len(support_dataset.cases) == 30
    assert all(c.tags and c.expected for c in support_dataset.cases)


def test_router_reply_parsing_is_forgiving() -> None:
    assert parse_route('Sure: {"topic": "refund", "urgent": true}')["topic"] == "refund"
    assert parse_route("not json") == {"topic": None, "order_id": None, "urgent": False}
    assert parse_route('{"topic": "made-up"}')["topic"] is None
