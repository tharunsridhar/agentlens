"""Remove secrets from payloads before they are stored."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

REDACTED = "[REDACTED]"
HOOK_FAILED = "[REDACTION FAILED]"

RedactHook = Callable[[str], str]

_TOKEN = r"[A-Za-z0-9._~+/-]"

# Each rule has a marker: plain text that every match must contain. Checking for it first is
# far cheaper than running the pattern, and most payloads contain none of them.
_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "PRIVATE KEY",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?"
            r"(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
            re.DOTALL,
        ),
        REDACTED,
    ),
    # OpenAI, Anthropic and compatible keys. The lookbehind keeps words like "risk-..." intact.
    (
        "sk-",
        re.compile(
            r"sk-(?<![A-Za-z0-9]sk-)"
            r"(?:(?=[A-Za-z0-9_-]*[0-9A-Z])[A-Za-z0-9_-]{8,}|[A-Za-z0-9_-]{20,})"
        ),
        REDACTED,
    ),
    ("sk_", re.compile(r"sk_(?:live|test)_[A-Za-z0-9]{8,}"), REDACTED),
    ("rk_", re.compile(r"rk_(?:live|test)_[A-Za-z0-9]{8,}"), REDACTED),
    ("AKIA", re.compile(r"AKIA(?<![A-Za-z0-9]AKIA)[0-9A-Z]{12,}"), REDACTED),
    ("ASIA", re.compile(r"ASIA(?<![A-Za-z0-9]ASIA)[0-9A-Z]{12,}"), REDACTED),
    ("gh", re.compile(r"gh[pousr]_[A-Za-z0-9]{10,}"), REDACTED),
    ("github_pat_", re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), REDACTED),
    ("AIza", re.compile(r"AIza[0-9A-Za-z_-]{20,}"), REDACTED),
    ("xox", re.compile(r"xox[abposr]-[A-Za-z0-9-]{10,}"), REDACTED),
    ("gsk_", re.compile(r"gsk_[A-Za-z0-9]{16,}"), REDACTED),
    ("hf_", re.compile(r"hf_(?<![A-Za-z0-9]hf_)[A-Za-z0-9]{20,}"), REDACTED),
    (
        "eyJ",
        re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{5,}"),
        REDACTED,
    ),
)

# Matched without regard to case, so its marker is looked up in the lowercased text.
_BEARER = re.compile(
    rf"\b((?i:bearer))\s+(?:(?={_TOKEN}*\d){_TOKEN}{{8,}}|{_TOKEN}{{20,}})=*",
)
# No supported secret is shorter than this.
_SHORTEST_SECRET = 11


def redact_text(text: str, hook: RedactHook | None = None) -> str:
    """Replace API keys and tokens in ``text``, then apply the optional user hook.

    A hook that raises or returns something that is not a string causes the whole value to
    be replaced, so a broken hook can never leak the data it was meant to remove.
    """
    if len(text) >= _SHORTEST_SECRET:
        for marker, pattern, replacement in _RULES:
            if marker in text:
                text = pattern.sub(replacement, text)
        if "bearer" in text.lower():
            text = _BEARER.sub(rf"\1 {REDACTED}", text)
    if hook is not None:
        try:
            result = hook(text)
        except Exception:
            logger.warning("The redact hook raised; the value was replaced.", exc_info=True)
            return HOOK_FAILED
        if not isinstance(result, str):
            logger.warning("The redact hook did not return a string; the value was replaced.")
            return HOOK_FAILED
        text = result
    if not text.isascii():
        # Lone surrogates cannot be written to SQLite.
        text = text.encode("utf-8", "replace").decode("utf-8")
    return text


def redact_value(value: Any, hook: RedactHook | None = None) -> Any:
    """Apply :func:`redact_text` to every string in a JSON-safe value, keys included."""
    if isinstance(value, str):
        return redact_text(value, hook)
    if isinstance(value, dict):
        # Keys are scrubbed by the built-in patterns only: a user hook that rewrites field
        # names would merge unrelated entries.
        return {
            (redact_text(k) if isinstance(k, str) else k): redact_value(v, hook)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return [redact_value(v, hook) for v in value]
    return value
