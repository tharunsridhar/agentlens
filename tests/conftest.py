"""Shared fixtures. Every test gets its own database and no access to the network."""

from __future__ import annotations

import os
import socket
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine

from agentlens.datasets import Dataset, load_dataset
from agentlens.db import make_engine
from agentlens.testing import FakeChatModel

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "support_agent"
ONE_SECOND = timedelta(seconds=1)
_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def _isolate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setenv("AGENTLENS_DB", str(tmp_path / "agentlens.db"))
    if request.node.get_closest_marker("live"):
        return
    monkeypatch.delenv("AGENTLENS_JUDGE_MODEL", raising=False)
    monkeypatch.delenv("AGENTLENS_AGENT_MODEL", raising=False)
    if os.environ.get("AGENTLENS_LIVE") != "1":
        _block_network(monkeypatch)


def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    real_connect = socket.socket.connect

    def guarded(sock: socket.socket, address: Any) -> Any:
        if isinstance(address, tuple) and address[0] not in _LOOPBACK:
            raise AssertionError(f"A test tried to reach the network: {address}")
        return real_connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)


@pytest.fixture
def db_file(tmp_path: Path) -> Path:
    return tmp_path / "agentlens.db"


@pytest.fixture
def engine(db_file: Path) -> Engine:
    return make_engine(db_file)


@pytest.fixture
def fake_model() -> FakeChatModel:
    return FakeChatModel(responses=["a scripted reply"])


@pytest.fixture(scope="session")
def support_dataset() -> Dataset:
    return load_dataset(EXAMPLE / "dataset.jsonl")
