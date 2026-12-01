"""Settings read from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

DB_ENV = "AGENTLENS_DB"
JUDGE_ENV = "AGENTLENS_JUDGE_MODEL"
DEFAULT_DB = "agentlens.db"


def db_path(override: str | os.PathLike[str] | None = None) -> Path:
    """Return the SQLite file to use: argument first, then ``AGENTLENS_DB``, then the default."""
    raw = override or os.environ.get(DB_ENV) or DEFAULT_DB
    return Path(raw).expanduser().resolve()


def judge_model_spec() -> str | None:
    """Return the ``provider:model`` string for the LLM judge, or None when unset."""
    value = os.environ.get(JUDGE_ENV, "").strip()
    return value or None
