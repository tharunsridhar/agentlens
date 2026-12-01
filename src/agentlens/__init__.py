"""AgentLens: trace and evaluate LangGraph agents."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

if TYPE_CHECKING:
    from agentlens.handler import AgentLensHandler

__all__ = ["AgentLensHandler", "__version__"]


def __getattr__(name: str) -> Any:
    """Import the handler lazily so that ``import agentlens`` stays cheap."""
    if name == "AgentLensHandler":
        return import_module("agentlens.handler").AgentLensHandler
    raise AttributeError(f"module 'agentlens' has no attribute {name!r}")
