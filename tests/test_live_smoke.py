"""Rehearse the live smoke test: the real Groq client against a stand-in server on localhost."""

from __future__ import annotations

import io
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from agentlens.testing import estimate_tokens
from examples.support_agent import fake_brain
from scripts import live_smoke

pytest.importorskip("langchain_groq")

KEY = "gsk_rehearsalOnlyNotARealKey0123456789"
MODEL = "groq:stand-in-model"


def _reply(messages: list[dict[str, Any]]) -> str:
    system = messages[0]["content"] if messages[0]["role"] == "system" else ""
    user = messages[-1]["content"]
    if system.startswith("You grade"):
        score = 1 if "Go away" in user else 4
        return json.dumps({"score": score, "reasoning": "stand-in verdict"})
    if not system:
        return "ready"
    return fake_brain.respond([SystemMessage(system), HumanMessage(user)])


class Provider(BaseHTTPRequestHandler):
    """Answers like an OpenAI compatible chat completions endpoint."""

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers["Authorization"] != f"Bearer {KEY}":
            self._send(401, {"error": {"message": "Invalid API Key"}})
            return
        text = _reply(body["messages"])
        prompt = sum(estimate_tokens(m["content"]) for m in body["messages"])
        completion = estimate_tokens(text)
        self._send(
            200,
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "total_tokens": prompt + completion,
                },
            },
        )

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("GROQ_API_BASE", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    for variable in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(variable, raising=False)
    # The script sets these; registering them here restores them afterwards.
    monkeypatch.setenv("AGENTLENS_AGENT_MODEL", "")
    monkeypatch.setenv("AGENTLENS_JUDGE_MODEL", "")
    yield
    server.shutdown()
    server.server_close()


def test_every_check_passes_through_the_real_client(
    provider: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "live.md"
    code = live_smoke.main(["--model", MODEL, "--report", str(report)])
    printed = capsys.readouterr().out
    assert code == 0, printed
    assert "FAIL" not in printed
    text = report.read_text(encoding="utf-8")
    assert "Agent model: groq:stand-in-model" in text
    assert "| order-01 | ok |" in text
    assert KEY not in text and KEY not in printed


def test_wrong_key_is_a_clear_error(
    provider: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wrong = "gsk_thisKeyIsWrong00000000000000"
    monkeypatch.setenv("GROQ_API_KEY", wrong)
    code = live_smoke.main(["--model", MODEL, "--report", str(tmp_path / "live.md")])
    error = capsys.readouterr().err
    assert code == 2
    assert "could not be called" in error
    assert wrong not in error


def test_rate_limit_is_explained_and_account_ids_are_removed(
    provider: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(live_smoke, "RETRY_DELAY", 0)
    normal = Provider.do_POST

    def limited(handler: Provider) -> None:
        length = int(handler.headers["Content-Length"])
        raw = handler.rfile.read(length)
        if b"Where is order A1001" in raw and b"Context:" in raw:
            message = (
                "Rate limit reached in organization `org_01abcdefgh2345` on tokens per day (TPD)"
            )
            handler.send_response(429)
            handler.send_header("retry-after-ms", "1")
            body = json.dumps({"error": {"message": message, "code": "rate_limit_exceeded"}})
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body.encode())
            return
        handler.rfile = io.BytesIO(raw)
        normal(handler)

    monkeypatch.setattr(Provider, "do_POST", limited)
    report = tmp_path / "live.md"
    assert live_smoke.main(["--model", MODEL, "--report", str(report)]) == 1
    printed = capsys.readouterr().out
    assert "FAIL  every agent run finished: 4 of 5" in printed
    assert "rate limit was reached" in printed and "tokens per day (TPD)" in printed
    assert "PASS  provider token counts recorded on every answered call" in printed
    text = report.read_text(encoding="utf-8")
    assert "org_01abcdefgh2345" not in text and "[ACCOUNT]" in text


@pytest.mark.parametrize(
    ("model", "message"),
    [("nonsense", "provider:model"), ("acme:model", "provider:model")],
)
def test_bad_model_value(model: str, message: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert live_smoke.main(["--model", model]) == 2
    assert message in capsys.readouterr().err


def test_missing_key_is_named(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert live_smoke.main(["--model", MODEL]) == 2
    assert "GROQ_API_KEY" in capsys.readouterr().err
