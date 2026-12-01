"""Dataset loading and hashing, D-001 to D-007."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from eval_helpers import FIXTURES

from agentlens.datasets import dataset_hash, load_dataset
from agentlens.errors import DatasetError
from agentlens.models import Case


def write(tmp_path: Path, *lines: object) -> Path:
    path = tmp_path / "data.jsonl"
    text = "\n".join(x if isinstance(x, str) else json.dumps(x) for x in lines)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def test_d001_valid_file_loads_all_cases_and_tags() -> None:
    dataset = load_dataset(FIXTURES / "valid.jsonl")

    assert dataset.name == "valid"
    assert [c.id for c in dataset.cases] == ["c1", "c2", "c3"]
    assert dataset.cases[0].tags == ["account", "easy"]
    assert dataset.cases[2].expected is None
    assert len(dataset.hash) == 64


def test_unicode_is_preserved() -> None:
    case = load_dataset(FIXTURES / "unicode.jsonl").cases[0]

    assert case.input == {"q": "Café ☕ 你好 🚀"}
    assert case.tags == ["émoji"]


def test_unicode_line_separator_inside_a_string_does_not_split_the_line(tmp_path: Path) -> None:
    path = tmp_path / "sep.jsonl"
    path.write_text('{"id": "a", "input": "one two"}\r\n', encoding="utf-8")

    assert load_dataset(path).cases[0].input == "one two"


def test_utf8_bom_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "bom.jsonl"
    path.write_text('{"id": "a", "input": 1}\n', encoding="utf-8-sig")

    assert load_dataset(path).cases[0].id == "a"


def test_d002_malformed_line_names_file_line_and_reason() -> None:
    with pytest.raises(DatasetError) as excinfo:
        load_dataset(FIXTURES / "malformed.jsonl")

    message = str(excinfo.value)
    assert "malformed.jsonl:2:" in message
    assert "invalid JSON" in message


def test_d003_duplicate_ids_are_all_listed() -> None:
    with pytest.raises(DatasetError) as excinfo:
        load_dataset(FIXTURES / "duplicate_ids.jsonl")

    message = str(excinfo.value)
    assert "duplicate case id 'c1' on lines 1, 3" in message
    assert "duplicate case id 'c2' on lines 2, 4" in message


def test_d004_missing_input_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="missing required field: input"):
        load_dataset(write(tmp_path, {"id": "a"}))


def test_d005_line_and_key_order_do_not_change_the_hash(tmp_path: Path) -> None:
    first = '{"id": "a", "input": {"x": 1, "y": 2}}'
    second = '{"id": "b", "input": 2, "tags": ["t"]}'
    reordered = '{"input": {"y": 2, "x": 1}, "id": "a"}'

    original = load_dataset(write(tmp_path, first, second)).hash
    shuffled = load_dataset(write(tmp_path, second, reordered)).hash

    assert original == shuffled


def test_d006_one_character_changes_the_hash() -> None:
    before = dataset_hash([Case(id="a", input="hello")])
    after = dataset_hash([Case(id="a", input="hellp")])

    assert before != after


def test_hash_is_the_sha256_of_canonical_json() -> None:
    # sha256 of [{"expected":null,"id":"a","input":1,"tags":[]}]
    import hashlib

    canonical = '[{"expected":null,"id":"a","input":1,"tags":[]}]'

    assert dataset_hash([Case(id="a", input=1)]) == hashlib.sha256(canonical.encode()).hexdigest()


def test_d007_empty_file_says_no_cases() -> None:
    with pytest.raises(DatasetError, match="has no cases"):
        load_dataset(FIXTURES / "empty.jsonl")


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="was not found"):
        load_dataset(tmp_path / "nope.jsonl")


def test_non_utf8_file(tmp_path: Path) -> None:
    path = tmp_path / "latin.jsonl"
    path.write_bytes(b'{"id": "a", "input": "\xff"}\n')

    with pytest.raises(DatasetError, match="not UTF-8"):
        load_dataset(path)


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("[1, 2]", "must be a JSON object"),
        ('{"id": "a", "input": NaN}', "NaN is not allowed"),
        ('{"id": 7, "input": 1}', "invalid case: id"),
        ('{"id": "", "input": 1}', "invalid case: id"),
        ('{"id": "a", "input": 1, "extra": 2}', "invalid case: extra"),
        ('{"id": "a", "input": 1, "tags": "x"}', "invalid case: tags"),
        ('{"id": "a", "input": 1, "expected": {"contains": "x"}}', "expected.contains"),
        ('{"id": "a", "input": 1, "expected": {"contains": []}}', "expected.contains"),
        ('{"id": "a", "input": 1, "expected": {"contains": [""]}}', "expected.contains"),
        ('{"id": "a", "input": 1, "expected": {"tools": [1]}}', "expected.tools"),
        ('{"id": "a", "input": 1, "expected": {"trajectory": {}}}', "expected.trajectory"),
        ('{"id": "a", "input": 1, "expected": {"tool_calls": [{"args": {}}]}}', "tool_calls"),
        (
            '{"id": "a", "input": 1, "expected": {"tool_calls": [{"name": "t", "args": 1}]}}',
            "tool_calls",
        ),
        ('{"id": "a", "input": 1, "expected": {"tool_calls": []}}', "tool_calls"),
        ('{"id": "a", "input": 1, "expected": {"output": null}}', "expected.output"),
        ('{"id": "a", "input": 1, "expected": {"schema": 3}}', "expected.schema"),
        ('{"id": "a", "input": 1, "expected": {"schema": {"type": "nope"}}}', "expected.schema"),
    ],
)
def test_invalid_lines(tmp_path: Path, line: str, reason: str) -> None:
    with pytest.raises(DatasetError, match=reason):
        load_dataset(write(tmp_path, line))


def test_empty_trajectory_and_custom_expected_keys_are_allowed(tmp_path: Path) -> None:
    path = write(tmp_path, {"id": "a", "input": 1, "expected": {"trajectory": [], "mine": 3}})

    assert load_dataset(path).cases[0].expected == {"trajectory": [], "mine": 3}


def test_long_problem_lists_are_cut(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="and 5 more problems"):
        load_dataset(write(tmp_path, *["nope"] * 25))
