"""A two-node LangGraph: node ``a`` calls the model, node ``b`` formats the answer."""

from __future__ import annotations

from typing import Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from agentlens.testing import FakeChatModel


class State(TypedDict, total=False):
    question: str
    draft: str
    output: str


def build_graph(model: BaseChatModel | None = None) -> Any:
    llm = model or FakeChatModel(responses=["hello world"])

    def a(state: State) -> State:
        return {"draft": str(llm.invoke(state["question"]).content)}

    def b(state: State) -> State:
        return {"output": state["draft"].upper()}

    graph = StateGraph(State)
    graph.add_node("a", a)
    graph.add_node("b", b)
    graph.add_edge(START, "a")
    graph.add_edge("a", "b")
    graph.add_edge("b", END)
    return graph.compile()
