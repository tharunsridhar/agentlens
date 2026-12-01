"""An agent that calls two tools in sequence."""

from __future__ import annotations

from typing import Any, TypedDict

from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph


@tool
def lookup_user(email: str) -> str:
    """Find a user id by email."""
    return "user-42"


@tool
def lookup_orders(user_id: str, limit: int = 5) -> list[str]:
    """List the orders of a user."""
    return [f"{user_id}-order-{i}" for i in range(min(limit, 2))]


class State(TypedDict, total=False):
    email: str
    output: str


def run_tools(state: State) -> State:
    user_id = lookup_user.invoke({"email": state["email"]})
    orders = lookup_orders.invoke({"user_id": user_id, "limit": 2})
    return {"output": ", ".join(orders)}


def build_graph() -> Any:
    graph = StateGraph(State)
    graph.add_node("tools", run_tools)
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    return graph.compile()
