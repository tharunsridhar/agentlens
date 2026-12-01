"""Exceptions shown to users. Messages are plain sentences that say what to do next."""

from __future__ import annotations


class AgentLensError(Exception):
    """Base class for all AgentLens errors."""


class UsageError(AgentLensError):
    """Bad input or configuration. The CLI maps this to exit code 2."""


class DatasetError(UsageError):
    """A dataset file could not be loaded or is not valid."""


class ExperimentNotFoundError(UsageError):
    """No experiment with the requested name exists."""

    def __init__(self, name: str) -> None:
        super().__init__(
            f"No experiment named '{name}' was found. Check the name or the AGENTLENS_DB path."
        )
        self.name = name
