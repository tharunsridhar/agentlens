"""Load, validate and hash JSONL datasets."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for
from pydantic import ValidationError

from agentlens.errors import DatasetError
from agentlens.models import Case

MAX_REPORTED_PROBLEMS = 20


@dataclass(frozen=True)
class Dataset:
    """A validated dataset file."""

    name: str
    path: Path
    cases: list[Case]
    hash: str


def dataset_hash(cases: Sequence[Case]) -> str:
    """SHA-256 of the canonical JSON of all cases sorted by id.

    Line order and key order do not change the hash.
    """
    ordered = [c.model_dump(mode="json") for c in sorted(cases, key=lambda c: c.id)]
    canonical = json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8", "surrogatepass")).hexdigest()


def load_dataset(path: str | Path) -> Dataset:
    """Read a JSONL dataset. Blank lines are ignored.

    Args:
        path: File with one case object per line.

    Raises:
        DatasetError: The file cannot be read, has no cases, or has invalid lines. The
            message names the file, the line number and the reason.
    """
    file = Path(path)
    try:
        text = file.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise DatasetError(f"Dataset file {file} was not found. Check the path.") from exc
    except UnicodeDecodeError as exc:
        raise DatasetError(f"Dataset file {file} is not UTF-8. Save it as UTF-8.") from exc
    except OSError as exc:
        raise DatasetError(f"Could not read dataset file {file}: {exc}.") from exc

    cases: list[Case] = []
    problems: list[str] = []
    lines_by_id: dict[str, list[int]] = {}
    # split on "\n" only: JSON strings may legally contain other line separator characters
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            case = _parse_case(line)
        except ValueError as exc:
            problems.append(f"{file}:{number}: {exc}")
            continue
        cases.append(case)
        lines_by_id.setdefault(case.id, []).append(number)

    for case_id, numbers in lines_by_id.items():
        if len(numbers) > 1:
            where = ", ".join(str(n) for n in numbers)
            problems.append(f"{file}: duplicate case id '{case_id}' on lines {where}")
    if problems:
        raise DatasetError(_format_problems(problems))
    if not cases:
        raise DatasetError(f"Dataset file {file} has no cases. Add one JSON object per line.")
    return Dataset(name=file.stem, path=file, cases=cases, hash=dataset_hash(cases))


def _parse_case(line: str) -> Case:
    try:
        data = json.loads(line, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg} at column {exc.colno}") from exc
    if not isinstance(data, dict):
        raise ValueError("each line must be a JSON object")
    missing = [key for key in ("id", "input") if key not in data]
    if missing:
        raise ValueError("missing required field: " + ", ".join(missing))
    try:
        case = Case.model_validate(data)
    except ValidationError as exc:
        reasons = "; ".join(
            f"{'.'.join(str(p) for p in error['loc'])}: {error['msg']}" for error in exc.errors()
        )
        raise ValueError(f"invalid case: {reasons}") from exc
    if case.expected is not None:
        _check_expected(case.expected)
    return case


def _reject_constant(name: str) -> Any:
    raise ValueError(f"invalid JSON: {name} is not allowed")


def _check_expected(expected: dict[str, Any]) -> None:
    """Check the types of the expected keys that built-in evaluators read."""
    if "contains" in expected and not (
        _is_string_list(expected["contains"]) and expected["contains"]
    ):
        raise ValueError("expected.contains must be a non-empty list of non-empty strings")
    if "tools" in expected and not (_is_string_list(expected["tools"]) and expected["tools"]):
        raise ValueError("expected.tools must be a non-empty list of tool names")
    if "trajectory" in expected and not _is_string_list(expected["trajectory"]):
        raise ValueError("expected.trajectory must be a list of tool names")
    if "tool_calls" in expected:
        _check_tool_calls(expected["tool_calls"])
    if "output" in expected and expected["output"] is None:
        raise ValueError("expected.output must not be null; remove the key instead")
    if "schema" in expected:
        _check_schema(expected["schema"])


def _is_string_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) and v for v in value)


def _check_tool_calls(value: Any) -> None:
    problem = 'expected.tool_calls must be a non-empty list of {"name": str, "args": object}'
    if not isinstance(value, list) or not value:
        raise ValueError(problem)
    for call in value:
        if not (
            isinstance(call, dict)
            and set(call) <= {"name", "args"}
            and isinstance(call.get("name"), str)
            and call["name"]
            and isinstance(call.get("args", {}), dict)
        ):
            raise ValueError(problem)


def _check_schema(schema: Any) -> None:
    if not isinstance(schema, dict):
        raise ValueError("expected.schema must be a JSON Schema object")
    try:
        validator_for(schema).check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"expected.schema is not a valid JSON Schema: {exc.message}") from exc


def _format_problems(problems: list[str]) -> str:
    shown = problems[:MAX_REPORTED_PROBLEMS]
    if len(problems) > len(shown):
        shown.append(f"... and {len(problems) - len(shown)} more problems")
    return "\n".join(shown)
