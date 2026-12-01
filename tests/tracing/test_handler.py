"""Tracing tests T-001 to T-020."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, TypedDict
from uuid import uuid4

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import ToolException, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, interrupt

from agentlens import AgentLensHandler as LazyHandler
from agentlens.handler import AgentLensHandler
from agentlens.models import Span, SpanKind, SpanStatus
from agentlens.pricing import PRICES, estimate_cost, find_price, register_price
from agentlens.serialize import MAX_PAYLOAD_BYTES
from agentlens.testing import FakeChatModel
from agentlens.writer import MemorySink
from tests.fixtures.tool_agent import build_graph as build_tool_graph
from tests.fixtures.two_node_graph import build_graph as build_two_node_graph
from tests.tracing.conftest import Stored, by_name, single_node


def run_config(handler: AgentLensHandler) -> dict[str, Any]:
    return {"callbacks": [handler]}


def tree(spans: list[Span]) -> list[tuple[str, str, str | None]]:
    names = {s.id: s.name for s in spans}
    return sorted((s.name, s.kind.value, names.get(s.parent_span_id or "")) for s in spans)


def test_package_exports_the_handler() -> None:
    assert LazyHandler is AgentLensHandler


def test_t001_two_node_graph_builds_span_tree(handler: AgentLensHandler) -> None:
    result = build_two_node_graph().invoke({"question": "hi"}, config=run_config(handler))

    assert result["output"] == "HELLO WORLD"
    spans = handler.spans
    root = by_name(spans, "LangGraph")
    assert root.parent_span_id is None
    assert root.kind == SpanKind.CHAIN
    for name in ("a", "b"):
        node = by_name(spans, name)
        assert node.kind == SpanKind.NODE
        assert node.parent_span_id == root.id
    assert all(s.case_result_id == "case-1" for s in spans)
    assert all(s.ended_at and s.ended_at >= s.started_at for s in spans)
    assert len({s.id for s in spans}) == len(spans) == 4


def test_t002_llm_span_has_model_messages_output_and_parent(handler: AgentLensHandler) -> None:
    build_two_node_graph().invoke({"question": "what is up"}, config=run_config(handler))

    [llm] = [s for s in handler.spans if s.kind == SpanKind.LLM]
    assert llm.model == "fake-model"
    assert llm.input == [{"role": "human", "content": "what is up"}]
    assert llm.output["content"] == "hello world"
    assert llm.parent_span_id == by_name(handler.spans, "a").id
    assert llm.attributes["params"]["temperature"] == 0


def test_t003_tool_span_records_name_args_and_result(handler: AgentLensHandler) -> None:
    build_tool_graph().invoke({"email": "a@example.com"}, config=run_config(handler))

    first, second = [s for s in handler.spans if s.kind == SpanKind.TOOL]
    assert (first.name, first.input, first.output) == (
        "lookup_user",
        {"email": "a@example.com"},
        "user-42",
    )
    assert second.name == "lookup_orders"
    assert second.input == {"user_id": "user-42", "limit": 2}
    assert second.output == ["user-42-order-0", "user-42-order-1"]
    assert first.status == second.status == SpanStatus.OK
    assert first.parent_span_id == by_name(handler.spans, "tools").id


def test_tool_called_with_a_tool_call_records_content_and_id(handler: AgentLensHandler) -> None:
    @tool
    def echo(text: str) -> str:
        """Echo."""
        return text

    call = {"type": "tool_call", "id": "call-7", "name": "echo", "args": {"text": "yo"}}
    echo.invoke(call, config=run_config(handler))

    [span] = handler.spans
    assert span.output == "yo"
    assert span.input == {"text": "yo"}
    assert span.attributes["tool_call_id"] == "call-7"


def test_handled_tool_exception_marks_span_as_error(handler: AgentLensHandler) -> None:
    @tool
    def strict(text: str) -> str:
        """Always refuses."""
        raise ToolException("not allowed")

    strict.handle_tool_error = True
    call = {"type": "tool_call", "id": "1", "name": "strict", "args": {"text": "x"}}
    message = strict.invoke(call, config=run_config(handler))

    assert message.status == "error"
    [span] = handler.spans
    assert span.status == SpanStatus.ERROR
    assert span.error == "not allowed"


def test_t004_tool_error_is_recorded_and_agent_result_is_unaffected(
    handler: AgentLensHandler,
) -> None:
    @tool
    def explode(n: int) -> int:
        """Always fails."""
        raise ValueError("bad number")

    def work(state: dict[str, Any]) -> dict[str, Any]:
        try:
            explode.invoke({"n": 1})
        except ValueError:
            return {"output": "recovered"}
        return {"output": "unreachable"}

    result = single_node(work).invoke({"question": "q"}, config=run_config(handler))

    assert result["output"] == "recovered"
    span = by_name(handler.spans, "explode")
    assert span.status == SpanStatus.ERROR
    assert span.error == "ValueError: bad number"
    assert span.attributes["error_type"] == "ValueError"
    assert by_name(handler.spans, "work").status == SpanStatus.OK


def test_node_error_reaches_the_caller_and_is_traced(handler: AgentLensHandler) -> None:
    def work(state: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("node broke")

    with pytest.raises(RuntimeError, match="node broke"):
        single_node(work).invoke({"question": "q"}, config=run_config(handler))

    assert {s.status for s in handler.spans} == {SpanStatus.ERROR}
    assert by_name(handler.spans, "work").error == "RuntimeError: node broke"


class BrokenSink:
    def __init__(self) -> None:
        self.attempts = 0

    def write(self, item: object) -> None:
        self.attempts += 1
        raise OSError("disk on fire")

    def flush(self) -> None:
        raise OSError("disk on fire")


def test_t005_sink_failure_never_reaches_the_agent(caplog: pytest.LogCaptureFixture) -> None:
    sink = BrokenSink()
    handler = AgentLensHandler(sink=sink, case_result_id="c")

    result = build_two_node_graph().invoke({"question": "hi"}, config=run_config(handler))
    handler.flush()

    assert result["output"] == "HELLO WORLD"
    assert sink.attempts == 4
    assert "could not save a trace record" in caplog.text
    assert len(handler.spans) == 4


def test_unusable_database_path_does_not_break_the_agent(tmp_path: Path) -> None:
    blocker = tmp_path / "a-file"
    blocker.write_text("x")
    handler = AgentLensHandler(db_path=blocker / "nested" / "x.db")

    result = build_two_node_graph().invoke({"question": "hi"}, config=run_config(handler))

    assert result["output"] == "HELLO WORLD"


@pytest.mark.parametrize(
    ("event", "args"),
    [
        ("on_chain_start", (None, None)),
        ("on_chain_end", (None,)),
        ("on_chain_error", (None,)),
        ("on_chat_model_start", (None, None)),
        ("on_llm_start", (None, None)),
        ("on_llm_new_token", (None,)),
        ("on_llm_end", (None,)),
        ("on_llm_error", (None,)),
        ("on_tool_start", (None, None)),
        ("on_tool_end", (None,)),
        ("on_tool_error", (None,)),
        ("on_retriever_start", (None, None)),
        ("on_retriever_end", (None,)),
        ("on_retriever_error", (None,)),
        ("on_retry", (None,)),
    ],
)
@pytest.mark.parametrize("with_run_id", [False, True])
def test_t006_malformed_events_do_not_crash(
    event: str, args: tuple[Any, ...], with_run_id: bool
) -> None:
    handler = AgentLensHandler(sink=MemorySink(), case_result_id="c")
    kwargs: dict[str, Any] = {"run_id": uuid4()} if with_run_id else {}

    getattr(handler, event)(*args, **kwargs)


def test_t006_llm_end_without_response_marks_span_partial(handler: AgentLensHandler) -> None:
    run_id = uuid4()
    handler.on_llm_start({}, ["p"], run_id=run_id)
    handler.on_llm_end(None, run_id=run_id)

    [span] = handler.spans
    assert span.attributes["partial"] is True
    assert span.prompt_tokens is None


def test_t006_nonsense_payload_types_are_tolerated(handler: AgentLensHandler) -> None:
    run_id = uuid4()
    handler.on_chain_start("not a dict", object(), run_id=run_id, metadata=None, name=123)
    handler.on_chain_end(object(), run_id=run_id)

    [span] = handler.spans
    assert span.name == "123"


def test_internal_failure_is_logged_not_raised(
    handler: AgentLensHandler, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("internal bug")

    monkeypatch.setattr(handler, "_start", boom)
    handler.on_chain_start({}, {}, run_id=uuid4())

    assert "tracing failed in on_chain_start" in caplog.text


def test_unprocessable_output_still_closes_the_span(
    handler: AgentLensHandler, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = uuid4()
    handler.on_chain_start({}, {}, run_id=run_id)

    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("cannot redact")

    monkeypatch.setattr(handler, "_clean", boom)
    handler.on_chain_end({"secret": "value"}, run_id=run_id)

    [span] = handler.spans
    assert span.output is None
    assert span.attributes["partial"] is True


def test_t007_token_usage_is_stored(handler: AgentLensHandler) -> None:
    FakeChatModel(responses=["one two three"]).invoke("a b", config=run_config(handler))

    [span] = handler.spans
    assert (span.prompt_tokens, span.completion_tokens) == (2, 3)


def test_t007_token_usage_from_llm_output(handler: AgentLensHandler) -> None:
    from langchain_core.outputs import Generation, LLMResult

    run_id = uuid4()
    handler.on_llm_start({}, ["p"], run_id=run_id, metadata={"ls_model_name": "gpt-4o-mini"})
    handler.on_llm_end(
        LLMResult(
            generations=[[Generation(text="done")]],
            llm_output={"token_usage": {"prompt_tokens": 1000, "completion_tokens": 2000}},
        ),
        run_id=run_id,
    )

    [span] = handler.spans
    assert (span.prompt_tokens, span.completion_tokens) == (1000, 2000)
    assert span.output == "done"
    assert span.cost == pytest.approx(0.00015 + 0.0012)


def test_t008_missing_token_usage_stays_none(handler: AgentLensHandler) -> None:
    FakeChatModel(report_usage=False).invoke("hi", config=run_config(handler))
    FakeListLLM(responses=["x"]).invoke("hi", config=run_config(handler))

    for span in handler.spans:
        assert span.prompt_tokens is None
        assert span.completion_tokens is None
        assert span.cost is None


def test_t009_known_model_cost(handler: AgentLensHandler) -> None:
    FakeChatModel(responses=["one two three"]).invoke("a b", config=run_config(handler))

    [span] = handler.spans
    price = PRICES["fake-model"]
    expected = (2 * price.input_per_1k + 3 * price.output_per_1k) / 1000
    assert span.cost == pytest.approx(expected, abs=1e-6)
    assert span.cost == pytest.approx(0.000008, abs=1e-9)


def test_t010_unknown_model_has_no_cost_and_run_is_partial(
    db_file: Path, stored: Callable[[Path], Stored]
) -> None:
    handler = AgentLensHandler(db_path=db_file)
    FakeChatModel(model_name="fake-unpriced").invoke("hi", config=run_config(handler))
    handler.flush()

    data = stored(db_file)
    [span] = data.spans()
    [run] = data.runs()
    assert span.cost is None
    assert span.model == "fake-unpriced"
    assert run.total_cost is None
    assert run.cost_partial is True


def test_pricing_lookup_and_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agentlens.pricing.PRICES", dict(PRICES))
    assert find_price("openai:gpt-4o-mini-2024-07-18") == find_price("gpt-4o-mini")
    assert find_price("claude-haiku-4-5-20251001") == find_price("claude-haiku-4-5")
    assert find_price("gpt-4o-mini-audio") is None
    assert estimate_cost(None, 1, 1) is None
    assert estimate_cost("fake-model", None, 1) is None
    assert estimate_cost("mine", 1000, 1000) is None
    register_price("mine", 1.0, 2.0)
    assert estimate_cost("mine", 1000, 1000) == pytest.approx(3.0)
    assert estimate_cost("m", 1000, 0, table={"m": (5.0, 0.0)}) == pytest.approx(5.0)  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="negative"):
        register_price("bad", -1, 0)
    with pytest.raises(ValueError, match="empty"):
        register_price("", 1, 1)


async def test_t011_async_run_builds_the_same_tree() -> None:
    sync_handler = AgentLensHandler(sink=MemorySink(), case_result_id="s")
    async_handler = AgentLensHandler(sink=MemorySink(), case_result_id="a")

    build_two_node_graph().invoke({"question": "hi"}, config=run_config(sync_handler))
    await build_two_node_graph().ainvoke({"question": "hi"}, config=run_config(async_handler))

    assert tree(async_handler.spans) == tree(sync_handler.spans)
    assert [s.name for s in async_handler.spans] == [s.name for s in sync_handler.spans]


async def test_t012_streaming_gives_one_complete_llm_span(handler: AgentLensHandler) -> None:
    model = FakeChatModel(responses=["alpha beta gamma"])

    chunks = [c.content async for c in model.astream("go", config=run_config(handler))]

    assert "".join(str(c) for c in chunks) == "alpha beta gamma"
    [span] = handler.spans
    assert span.kind == SpanKind.LLM
    assert span.output["content"] == "alpha beta gamma"
    assert (span.prompt_tokens, span.completion_tokens) == (1, 3)
    assert span.attributes["streaming"] is True
    assert span.attributes["first_token_ms"] >= 0


def test_t012_sync_streaming(handler: AgentLensHandler) -> None:
    list(FakeChatModel(responses=["a b"]).stream("go", config=run_config(handler)))

    [span] = handler.spans
    assert span.output["content"] == "a b"


def test_failed_stream_keeps_partial_output(handler: AgentLensHandler) -> None:
    run_id = uuid4()
    handler.on_chat_model_start({}, [[]], run_id=run_id)
    handler.on_llm_new_token(token="half ", run_id=run_id)
    handler.on_llm_new_token(token="way", run_id=run_id)
    handler.on_llm_error(TimeoutError("slow"), run_id=run_id)

    [span] = handler.spans
    assert span.output == "half way"
    assert span.error == "TimeoutError: slow"


def _merge(left: list[str], right: list[str]) -> list[str]:
    return left + right


class Parallel(TypedDict, total=False):
    seen: Annotated[list[str], _merge]


def test_t013_parallel_branches_share_a_parent(handler: AgentLensHandler) -> None:
    def branch(name: str) -> Callable[[Parallel], Parallel]:
        @tool
        def mark(text: str) -> str:
            """Mark."""
            return text

        def node(state: Parallel) -> Parallel:
            time.sleep(0.01)
            return {"seen": [mark.invoke({"text": name})]}

        return node

    graph = StateGraph(Parallel)
    for name in ("left", "right"):
        graph.add_node(name, branch(name))
        graph.add_edge(START, name)
        graph.add_edge(name, END)
    graph.compile().invoke({"seen": []}, config=run_config(handler))

    spans = handler.spans
    root = by_name(spans, "LangGraph")
    left, right = by_name(spans, "left"), by_name(spans, "right")
    assert left.parent_span_id == right.parent_span_id == root.id
    tools = {s.input["text"]: s.parent_span_id for s in spans if s.kind == SpanKind.TOOL}
    assert tools == {"left": left.id, "right": right.id}


def test_t014_each_retry_attempt_is_recorded(handler: AgentLensHandler) -> None:
    calls = 0

    def work(state: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise ConnectionError("try again")
        return {"output": "ok"}

    policy = RetryPolicy(max_attempts=3, initial_interval=0.001, retry_on=ConnectionError)
    result = single_node(work, retry_policy=policy).invoke(
        {"question": "q"}, config=run_config(handler)
    )

    assert result["output"] == "ok"
    attempts = [s for s in handler.spans if s.name == "work"]
    assert [s.status.value for s in attempts] == ["error", "error", "ok"]
    assert [s.attributes.get("attempt") for s in attempts] == [None, 2, 3]
    assert by_name(handler.spans, "LangGraph").status == SpanStatus.OK


def test_t014_runnable_retry_records_every_model_call(handler: AgentLensHandler) -> None:
    model = FakeChatModel(errors=[ConnectionError("one")])

    model.with_retry(stop_after_attempt=2, wait_exponential_jitter=False).invoke(
        "hi", config=run_config(handler)
    )

    llm = [s for s in handler.spans if s.kind == SpanKind.LLM]
    assert [s.status.value for s in llm] == ["error", "ok"]


def test_interrupt_is_not_an_error(handler: AgentLensHandler) -> None:
    def work(state: dict[str, Any]) -> dict[str, Any]:
        interrupt("approve?")
        return {}

    graph = StateGraph(Parallel)
    graph.add_node("work", work)
    graph.add_edge(START, "work")
    app = graph.compile(checkpointer=InMemorySaver())
    app.invoke({"seen": []}, config={**run_config(handler), "configurable": {"thread_id": "1"}})

    span = by_name(handler.spans, "work")
    assert span.status == SpanStatus.OK
    assert span.attributes["interrupted"] == "GraphInterrupt"


def test_subgraph_nesting(handler: AgentLensHandler) -> None:
    inner = build_two_node_graph()

    class Outer(TypedDict, total=False):
        question: str
        output: str

    graph = StateGraph(Outer)
    graph.add_node("sub", inner)
    graph.add_edge(START, "sub")
    graph.compile().invoke({"question": "q"}, config=run_config(handler))

    spans = handler.spans
    sub = by_name(spans, "sub")
    assert sub.kind == SpanKind.NODE
    assert {by_name(spans, n).kind for n in ("a", "b")} == {SpanKind.NODE}
    ids = {s.id: s for s in spans}
    parent = ids[by_name(spans, "a").parent_span_id or ""]
    while parent.id != sub.id:
        parent = ids[parent.parent_span_id or ""]


def test_runnable_named_like_its_node_is_a_chain(handler: AgentLensHandler) -> None:
    node_id, inner_id = uuid4(), uuid4()
    metadata = {"langgraph_node": "work"}
    handler.on_chain_start({}, {}, run_id=node_id, name="work", metadata=metadata)
    handler.on_chain_start(
        {}, {}, run_id=inner_id, parent_run_id=node_id, name="work", metadata=metadata
    )
    handler.on_chain_end({}, run_id=inner_id)
    handler.on_chain_end({}, run_id=node_id)

    assert [s.kind for s in handler.spans] == [SpanKind.NODE, SpanKind.CHAIN]


def test_hidden_steps_are_skipped_and_children_reattached(handler: AgentLensHandler) -> None:
    root, hidden, child = uuid4(), uuid4(), uuid4()
    handler.on_chain_start({}, {}, run_id=root, name="root")
    handler.on_chain_start(
        {}, {}, run_id=hidden, parent_run_id=root, name="__hidden__", tags=["langsmith:hidden"]
    )
    handler.on_chain_start({}, {}, run_id=child, parent_run_id=hidden, name="child")
    for run_id in (child, hidden, root):
        handler.on_chain_end({}, run_id=run_id)

    assert tree(handler.spans) == [("child", "chain", "root"), ("root", "chain", None)]


class ListRetriever(BaseRetriever):
    fail: bool = False

    def _get_relevant_documents(self, query: str, *, run_manager: Any) -> list[Document]:
        if self.fail:
            raise LookupError("index missing")
        return [Document(page_content=f"about {query}", metadata={"id": 1})]


def test_retriever_spans(handler: AgentLensHandler) -> None:
    ListRetriever().invoke("billing", config=run_config(handler))
    with pytest.raises(LookupError):
        ListRetriever(fail=True).invoke("x", config=run_config(handler))

    good, bad = handler.spans
    assert good.kind == SpanKind.RETRIEVER
    assert good.input == "billing"
    assert good.output[0]["page_content"] == "about billing"
    assert bad.error == "LookupError: index missing"


def test_runnable_retries_are_counted(handler: AgentLensHandler) -> None:
    run_id = uuid4()
    handler.on_chain_start({}, {}, run_id=run_id)
    handler.on_retry(None, run_id=run_id)
    handler.on_retry(None, run_id=run_id)
    handler.on_chain_end({}, run_id=run_id)

    assert handler.spans[0].attributes["retries"] == 2


def test_t015_large_payload_is_truncated(handler: AgentLensHandler) -> None:
    RunnableLambda(lambda x: x).invoke("x" * 100_000, config=run_config(handler))

    [span] = handler.spans
    assert span.attributes["truncated"] is True
    assert len(span.input.encode()) <= MAX_PAYLOAD_BYTES
    assert len(span.output.encode()) <= MAX_PAYLOAD_BYTES


def test_t015_large_structured_payload_and_error_are_truncated(handler: AgentLensHandler) -> None:
    run_id = uuid4()
    handler.on_chain_start({}, {"items": ["word"] * 40_000}, run_id=run_id)
    handler.on_chain_error(ValueError("y" * 100_000), run_id=run_id)

    [span] = handler.spans
    assert span.attributes["truncated"] is True
    assert isinstance(span.input, str)
    assert len((span.error or "").encode()) <= MAX_PAYLOAD_BYTES


def test_small_payload_is_not_flagged(handler: AgentLensHandler) -> None:
    RunnableLambda(lambda x: x).invoke("short", config=run_config(handler))

    assert "truncated" not in handler.spans[0].attributes


API_KEY = "sk-proj-AbC123def456GHI789jkl012MNO345"


def test_t016_api_keys_never_reach_the_sink(handler: AgentLensHandler, sink: MemorySink) -> None:
    @tool
    def call_api(token: str) -> str:
        """Call."""
        raise PermissionError(f"rejected {token}")

    FakeChatModel(responses=[f"your key is {API_KEY}"]).invoke(
        f"use {API_KEY} please", config=run_config(handler)
    )
    with pytest.raises(PermissionError):
        call_api.invoke({"token": API_KEY}, config=run_config(handler))

    dumped = json.dumps([s.model_dump(mode="json") for s in sink.spans])
    assert API_KEY not in dumped
    assert "[REDACTED]" in dumped


def test_t016_key_cut_by_truncation_is_still_redacted(handler: AgentLensHandler) -> None:
    payload = "a " * ((MAX_PAYLOAD_BYTES // 2) - 6) + API_KEY
    RunnableLambda(lambda x: x).invoke(payload, config=run_config(handler))

    assert "sk-proj" not in handler.spans[0].input


def test_t017_custom_hook_strips_email(sink: MemorySink) -> None:
    import re

    def strip_email(text: str) -> str:
        return re.sub(r"[\w.+-]+@[\w-]+\.\w+", "<email>", text)

    handler = AgentLensHandler(sink=sink, case_result_id="c", redact=strip_email)
    build_tool_graph().invoke({"email": "jane@example.com"}, config=run_config(handler))

    dumped = json.dumps([s.model_dump(mode="json") for s in sink.spans])
    assert "jane@example.com" not in dumped
    assert "<email>" in dumped


def test_t017_broken_hook_hides_the_value_instead_of_leaking(sink: MemorySink) -> None:
    def broken(text: str) -> str:
        raise RuntimeError("hook bug")

    handler = AgentLensHandler(sink=sink, case_result_id="c", redact=broken)
    result = RunnableLambda(lambda x: x).invoke("private", config=run_config(handler))

    assert result == "private"
    assert sink.spans[0].input == "[REDACTION FAILED]"


def test_t018_duration_matches_a_known_sleep(handler: AgentLensHandler) -> None:
    def nap(value: str) -> str:
        time.sleep(0.1)
        return value

    RunnableLambda(nap).invoke("x", config=run_config(handler))

    duration = handler.spans[0].duration_ms
    assert duration is not None
    assert 80 <= duration <= 120


def test_t019_reused_handler_keeps_runs_separate(
    db_file: Path, stored: Callable[[Path], Stored]
) -> None:
    handler = AgentLensHandler(project="support", run_name="v2", db_path=db_file)
    app = build_two_node_graph()

    app.invoke({"question": "first"}, config=run_config(handler))
    app.invoke({"question": "second"}, config=run_config(handler))
    handler.flush()

    data = stored(db_file)
    [experiment] = data.experiments()
    assert experiment.name == "adhoc:support"
    assert experiment.status == "completed"
    assert experiment.dataset_name == ""
    first, second = data.runs()
    assert first.id != second.id
    assert first.case_key.startswith("v2-")
    assert first.experiment_id == second.experiment_id == experiment.id
    for run, question in ((first, "first"), (second, "second")):
        spans = [s for s in data.spans() if s.case_result_id == run.id]
        assert len(spans) == 4
        assert json.loads(run.input_json) == {"question": question}
        assert run.status == "ok"
        assert run.total_tokens == sum(
            (s.prompt_tokens or 0) + (s.completion_tokens or 0) for s in spans
        )
        assert run.total_cost is not None
        assert run.cost_partial is False
        ids = {s.id for s in spans}
        assert all(s.parent_span_id in ids for s in spans if s.parent_span_id)
    assert experiment.finished_at == second.ended_at
    assert not handler._known
    assert not handler._open


def test_standalone_failed_run_is_saved_as_error(
    db_file: Path, stored: Callable[[Path], Stored]
) -> None:
    def work(state: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("boom")

    handler = AgentLensHandler(db_path=db_file)
    with pytest.raises(RuntimeError):
        single_node(work).invoke({"question": "q"}, config=run_config(handler))
    handler.flush()

    [run] = stored(db_file).runs()
    assert run.status == "error"
    assert run.error == "RuntimeError: boom"
    assert run.case_key.startswith("run-")


async def test_concurrent_runs_on_one_handler_do_not_mix(sink: MemorySink) -> None:
    handler = AgentLensHandler(sink=sink)
    app = build_two_node_graph()

    await asyncio.gather(
        *(app.ainvoke({"question": f"q{i}"}, config=run_config(handler)) for i in range(5))
    )

    assert len(sink.runs) == 5
    for record in sink.runs:
        spans = [s for s in sink.spans if s.case_result_id == record.run.id]
        assert len(spans) == 4
        [llm] = [s for s in spans if s.kind == SpanKind.LLM]
        assert llm.input[0]["content"] == record.run.input["question"]


def test_orphaned_child_is_closed_when_the_root_ends(handler: AgentLensHandler) -> None:
    root, child = uuid4(), uuid4()
    handler.on_chain_start({}, {}, run_id=root, name="root")
    handler.on_tool_start({"name": "lost"}, "{}", run_id=child, parent_run_id=root)
    handler.on_chain_end({}, run_id=root)
    handler.on_tool_end("late", run_id=child)

    lost = by_name(handler.spans, "lost")
    assert lost.status == SpanStatus.ERROR
    assert "did not finish" in (lost.error or "")
    assert len(handler.spans) == 2


def test_finalize_closes_open_spans_and_ignores_later_events(
    handler: AgentLensHandler, sink: MemorySink
) -> None:
    root, child, late = uuid4(), uuid4(), uuid4()
    handler.on_chain_start({}, {}, run_id=root, name="root")
    handler.on_chain_start({}, {}, run_id=child, parent_run_id=root, name="child")

    handler.finalize("timed out")
    handler.on_chain_end({"late": 1}, run_id=child)
    handler.on_chain_start({}, {}, run_id=late, name="late")

    assert [s.name for s in handler.spans] == ["root", "child"]
    assert {s.error for s in handler.spans} == {"timed out"}
    assert all(s.status == SpanStatus.ERROR and s.ended_at for s in sink.spans)
    assert sink.runs == []


def test_finalize_standalone_saves_the_run_and_stays_usable(sink: MemorySink) -> None:
    handler = AgentLensHandler(sink=sink)
    handler.on_chain_start({}, {}, run_id=uuid4(), name="root")

    handler.finalize("cancelled")
    RunnableLambda(lambda x: x).invoke("again", config=run_config(handler))

    assert [r.run.status.value for r in sink.runs] == ["error", "ok"]


async def test_cancelled_async_run_can_be_finalized(handler: AgentLensHandler) -> None:
    async def work(state: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(5)
        return {}

    app = single_node(work)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            app.ainvoke({"question": "q"}, config=run_config(handler)), timeout=0.05
        )
    handler.finalize("timed out")

    assert handler.spans
    assert all(s.ended_at is not None for s in handler.spans)
    assert by_name(handler.spans, "work").status == SpanStatus.ERROR


def test_t020_unicode_and_long_strings_round_trip(
    db_file: Path, stored: Callable[[Path], Stored]
) -> None:
    text = "héllo 👋 世界 \u0000 " + "z" * 20_000
    handler = AgentLensHandler(db_path=db_file)
    RunnableLambda(lambda x: x).invoke(text, config=run_config(handler))
    handler.flush()

    [span] = stored(db_file).spans()
    assert span.input == text
    assert span.output == text


def test_lone_surrogate_is_stored(db_file: Path, stored: Callable[[Path], Stored]) -> None:
    handler = AgentLensHandler(db_path=db_file)
    RunnableLambda(lambda x: "ok").invoke("bad \ud800 text", config=run_config(handler))
    handler.flush()

    [span] = stored(db_file).spans()
    assert span.input == "bad ? text"
