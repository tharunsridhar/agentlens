"""Turn arbitrary agent payloads into JSON-safe values and cap their size."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping
from datetime import date, datetime
from enum import Enum
from typing import Any
from uuid import UUID

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

MAX_PAYLOAD_BYTES = 64 * 1024
_MAX_DEPTH = 20


def to_jsonable(value: Any, _depth: int = 0) -> Any:
    """Convert ``value`` into plain dicts, lists, strings and numbers.

    Never raises. Objects with no sensible representation become their ``repr``.
    """
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if _depth >= _MAX_DEPTH:
        return "<max depth reached>"
    try:
        if isinstance(value, BaseMessage):
            return _message_to_dict(value, _depth)
        if isinstance(value, Mapping):
            return {str(k): to_jsonable(v, _depth + 1) for k, v in value.items()}
        if isinstance(value, list | tuple | set | frozenset):
            return [to_jsonable(v, _depth + 1) for v in value]
        if isinstance(value, BaseModel):
            return to_jsonable(value.model_dump(), _depth + 1)
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return to_jsonable(dataclasses.asdict(value), _depth + 1)
        if isinstance(value, Enum):
            return to_jsonable(value.value, _depth + 1)
        if isinstance(value, datetime | date):
            return value.isoformat()
        if isinstance(value, UUID):
            return str(value)
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return repr(value)
    except Exception:
        return f"<unserializable {type(value).__name__}>"


def _message_to_dict(message: BaseMessage, depth: int) -> dict[str, Any]:
    data: dict[str, Any] = {
        "role": message.type,
        "content": to_jsonable(message.content, depth + 1),
    }
    if message.name:
        data["name"] = message.name
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        data["tool_calls"] = to_jsonable(tool_calls, depth + 1)
    tool_call_id = getattr(message, "tool_call_id", None)
    if tool_call_id:
        data["tool_call_id"] = tool_call_id
    return data


def dumps(value: Any) -> str:
    """Serialize any value to compact JSON."""
    return json.dumps(to_jsonable(value), ensure_ascii=False, separators=(",", ":"))


def truncate_payload(value: Any, limit: int = MAX_PAYLOAD_BYTES) -> tuple[Any, bool]:
    """Cap a JSON-safe value at ``limit`` encoded bytes.

    Returns:
        The value (unchanged, or replaced by a cut string) and whether it was truncated.
    """
    if value is None:
        return None, False
    encoded = (value if isinstance(value, str) else dumps(value)).encode("utf-8", "replace")
    if len(encoded) <= limit:
        return value, False
    return encoded[:limit].decode("utf-8", errors="ignore"), True
