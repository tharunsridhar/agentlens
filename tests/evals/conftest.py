from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import Engine

from agentlens.db import make_engine


@pytest.fixture
def engine(tmp_path: Path) -> Engine:
    return make_engine(tmp_path / "eval.db")
