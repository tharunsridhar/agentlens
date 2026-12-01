"""Redaction patterns."""

from __future__ import annotations

import pytest

from agentlens.redact import HOOK_FAILED, REDACTED, redact_text, redact_value


@pytest.mark.parametrize(
    "secret",
    [
        "sk-abcdef1234567890",
        "sk-proj-AbCdEf_123456-xyz",
        "sk-ant-api03-" + "x" * 30,
        "sk_live_" + "51H8abcDEF" * 2,
        "AKIAIOSFODNN7EXAMPLE",
        "ASIAIOSFODNN7EXAMPLE",
        "ghp_" + "a1" * 18,
        "gho_" + "a1" * 18,
        "github_pat_" + "A1b2" * 10,
        "AIza" + "Sy9_" * 8,
        "xoxb-1234567890-abcdefghij",
        "gsk_" + "a1B2" * 8,
        "hf_" + "a1B2" * 8,
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.dozjgNryP4J3jVmNHl0w5N",
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----",
        "-----BEGIN PRIVATE KEY-----\nMIIEowIBAAKCAQEA cut off",
    ],
)
def test_secret_is_removed(secret: str) -> None:
    result = redact_text(f"before {secret}")

    assert REDACTED in result
    assert secret not in result
    assert result.startswith("before ")


@pytest.mark.parametrize("header", ["Bearer", "bearer", "BEARER"])
def test_bearer_token_keeps_the_scheme(header: str) -> None:
    assert redact_text(f"Authorization: {header} abc123.def456==") == (
        f"Authorization: {header} {REDACTED}"
    )


@pytest.mark.parametrize(
    "text",
    [
        "a risk-assessment-for-2026 report",
        "task-1234567890abcdef is queued",
        "install sk-learn-pipeline",
        "the bearer of this letter",
        "bearer responsibilities.",
        "ASKIAGAIN and half_baked ideas",
        "How do I reset my password?",
    ],
)
def test_ordinary_text_is_kept(text: str) -> None:
    assert redact_text(text) == text


def test_redact_value_walks_nested_structures() -> None:
    key = "sk-abcdef1234567890"
    value = {"headers": [{"auth": f"Bearer {key}"}], key: 3, "n": None, "pair": (key, 1.5)}

    result = redact_value(value)

    assert key not in str(result)
    assert result["n"] is None
    assert result["pair"] == [REDACTED, 1.5]


def test_hook_runs_after_builtin_rules_and_skips_keys() -> None:
    assert redact_value({"name": "bob"}, str.upper) == {"name": "BOB"}


def test_hook_returning_non_string_hides_the_value() -> None:
    assert redact_text("x", lambda text: None) == HOOK_FAILED  # type: ignore[arg-type,return-value]
