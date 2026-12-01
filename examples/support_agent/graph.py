"""Support agent: router, retrieve, answer.

Targets for the CLI:

* ``examples/support_agent/graph.py:app``            baseline prompts
* ``examples/support_agent/graph.py:app_improved``   better topic keywords
* ``examples/support_agent/graph.py:app_degraded``   a bad prompt change

The graphs use an offline fake model. Set ``AGENTLENS_AGENT_MODEL=provider:model`` to run
them against a real one.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentlens.testing import FakeChatModel
from examples.support_agent import fake_brain
from examples.support_agent.prompts import BASELINE, DEGRADED, IMPROVED, PromptSet
from examples.support_agent.tools import ARTICLES, create_ticket, get_order_status, search_kb

AGENT_MODEL_ENV = "AGENTLENS_AGENT_MODEL"


class SupportState(TypedDict, total=False):
    question: str
    topic: str | None
    order_id: str | None
    urgent: bool
    context: list[str]
    output: str


def default_model() -> BaseChatModel:
    """The model named in the environment, or the offline fake."""
    spec = os.environ.get(AGENT_MODEL_ENV, "").strip()
    if not spec:
        return FakeChatModel(responder=fake_brain.respond)
    from langchain.chat_models import init_chat_model

    provider, _, name = spec.partition(":")
    model: BaseChatModel = init_chat_model(name, model_provider=provider, temperature=0)
    return model


def parse_route(text: str) -> dict[str, Any]:
    """Read the router's JSON, tolerating extra text around it."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    topic = data.get("topic")
    return {
        "topic": topic if topic in ARTICLES else None,
        "order_id": data.get("order_id") or None,
        "urgent": bool(data.get("urgent")),
    }


def build_graph(
    prompts: PromptSet = BASELINE, model: BaseChatModel | None = None
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compile the agent for one prompt version."""
    llm = model or default_model()

    def router(state: SupportState) -> SupportState:
        reply = llm.invoke([SystemMessage(prompts.router), HumanMessage(state["question"])])
        return SupportState(**parse_route(str(reply.content)))

    def retrieve(state: SupportState) -> SupportState:
        context: list[str] = []
        if order_id := state.get("order_id"):
            context.append(get_order_status.invoke({"order_id": order_id}))
        elif topic := state.get("topic"):
            context.append(search_kb.invoke({"topic": topic}))
        if state.get("urgent"):
            ticket = {"summary": state["question"], "priority": "high"}
            context.append(create_ticket.invoke(ticket))
        return {"context": context}

    def answer(state: SupportState) -> SupportState:
        context = "\n".join(state.get("context", []))
        reply = llm.invoke(
            [
                SystemMessage(prompts.answer),
                HumanMessage(f"Question: {state['question']}\nContext:\n{context}"),
            ]
        )
        return {"output": str(reply.content)}

    graph = StateGraph(SupportState)
    graph.add_node("router", router)
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer", answer)
    graph.add_edge(START, "router")
    graph.add_edge("router", "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    return graph.compile(name="support_agent")


app = build_graph(BASELINE)
app_improved = build_graph(IMPROVED)
app_degraded = build_graph(DEGRADED)
