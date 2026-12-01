"""Deterministic, trajectory, budget and custom evaluators, E-001 to E-009 and E-015 to E-017."""

from __future__ import annotations

from pathlib import Path

import pytest
from eval_helpers import context, llm_span

from agentlens.errors import UsageError
from agentlens.evaluators import (
    RUN_FAILED_REASON,
    Contains,
    EvalContext,
    EvalResult,
    EvalStatus,
    Evaluator,
    ExactMatch,
    JsonSchemaValid,
    MaxCost,
    MaxLatency,
    Regex,
    StepBudget,
    ToolArgsMatch,
    ToolCalled,
    TrajectoryMatch,
    default_evaluators,
    evaluator,
    load_evaluators,
)
from agentlens.models import Case, RunStatus

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}


def test_e001_exact_match() -> None:
    equal = ExactMatch().run(context("yes", {"output": "yes"}))
    unequal = ExactMatch().run(context("Yes", {"output": "yes"}))

    assert (equal.score, equal.passed) == (1.0, True)
    assert (unequal.score, unequal.passed) == (0.0, False)


def test_exact_match_on_json_ignores_key_order() -> None:
    expected = {"output": {"a": 1, "b": [2]}}

    assert ExactMatch().run(context('{"b": [2], "a": 1}', expected)).score == 1.0
    assert ExactMatch().run(context({"b": [2], "a": 1}, expected)).score == 1.0
    assert ExactMatch().run(context("not json", expected)).score == 0.0


def test_e002_contains_all_keywords() -> None:
    result = Contains().run(
        context("A Reset Link is in your EMAIL", {"contains": ["reset link", "email"]})
    )

    assert (result.score, result.passed) == (1.0, True)


def test_e002_contains_missing_keyword_is_named() -> None:
    ctx = context("check your email", {"contains": ["reset link", "email"]})

    strict = Contains(threshold=1.0).run(ctx)
    default = Contains().run(ctx)

    assert (strict.score, strict.passed) == (0.5, False)
    assert default.passed is True  # the default threshold is 0.5
    assert strict.reason is not None and "'reset link'" in strict.reason
    assert strict.details == {"missing": ["reset link"]}


def test_contains_reads_non_string_output() -> None:
    assert Contains().run(context({"answer": "Refund"}, {"contains": ["refund"]})).score == 1.0


def test_e003_regex() -> None:
    check = Regex(r"TICKET-\d+", name="ticket")

    assert check.name == "ticket"
    assert check.run(context("opened TICKET-42")).score == 1.0
    assert check.run(context("opened nothing")).score == 0.0


def test_invalid_regex_is_a_usage_error() -> None:
    with pytest.raises(UsageError, match="Invalid regular expression"):
        Regex("(")


def test_e004_json_schema_valid_invalid_and_unparseable() -> None:
    check = JsonSchemaValid(SCHEMA)

    valid = check.run(context('{"answer": "ok"}'))
    invalid = check.run(context('{"answer": 3}'))
    broken = check.run(context("{answer"))

    assert valid.score == 1.0
    assert invalid.score == 0.0 and invalid.reason is not None and "answer" in invalid.reason
    assert broken.score == 0.0 and broken.reason is not None and "not valid JSON" in broken.reason


def test_json_schema_from_the_case_and_dict_output() -> None:
    check = JsonSchemaValid()

    assert check.run(context({"answer": "ok"}, {"schema": SCHEMA})).score == 1.0
    assert check.run(context({"answer": "ok"})).status == EvalStatus.SKIPPED


def test_bad_schemas_are_reported() -> None:
    with pytest.raises(UsageError, match="Invalid JSON Schema"):
        JsonSchemaValid({"type": "nope"})

    result = JsonSchemaValid().run(context("{}", {"schema": {"type": "nope"}}))

    assert result.status == EvalStatus.ERROR and result.score is None


def test_json_schema_never_downloads_remote_references() -> None:
    check = JsonSchemaValid({"$ref": "https://example.invalid/schema.json"})

    result = check.run(context("{}"))

    assert result.status == EvalStatus.ERROR
    assert result.reason is not None and "Unresolvable" in result.reason


def test_e005_tool_called() -> None:
    expected = {"tools": ["search_kb", "create_ticket"]}

    both = ToolCalled().run(context(expected=expected, tools=["create_ticket", "search_kb"]))
    one = ToolCalled().run(context(expected=expected, tools=["search_kb"]))
    none = ToolCalled().run(context(expected=expected))

    assert both.score == 1.0
    assert one.score == 0.5 and one.reason is not None and "create_ticket" in one.reason
    assert (none.score, none.passed) == (0.0, False)


def test_tool_called_counts_a_repeated_expectation_once() -> None:
    ctx = context(expected={"tools": ["a", "a", "b"]}, tools=["a"])

    assert ToolCalled().run(ctx).score == 0.5


def test_e006_tool_args_match_allows_extra_arguments() -> None:
    expected = {"tool_calls": [{"name": "get_order_status", "args": {"order_id": "A-1"}}]}
    ctx = context(expected=expected, tools=[("get_order_status", {"order_id": "A-1", "x": 2})])

    assert ToolArgsMatch().run(ctx).score == 1.0


def test_e006_wrong_args_show_a_diff() -> None:
    expected = {"tool_calls": [{"name": "get_order_status", "args": {"order_id": "A-1"}}]}
    ctx = context(expected=expected, tools=[("get_order_status", {"order_id": "B-2"})])

    result = ToolArgsMatch().run(ctx)

    assert (result.score, result.passed) == (0.0, False)
    assert result.details is not None
    assert result.details["mismatches"] == [
        {
            "name": "get_order_status",
            "expected_args": {"order_id": "A-1"},
            "actual_args": [{"order_id": "B-2"}],
        }
    ]


def test_tool_args_match_scores_the_fraction_and_parses_text_inputs() -> None:
    expected = {
        "tool_calls": [
            {"name": "a", "args": {"n": 1, "nested": {"k": [1, 2]}}},
            {"name": "b"},
            {"name": "c", "args": {"flag": True}},
            {"name": "d", "args": {"x": 1}},
        ]
    }
    ctx = context(
        expected=expected,
        tools=[
            ("a", "{'n': 1, 'nested': {'k': [1, 2], 'z': 0}}"),
            ("b", "free text"),
            ("c", '{"flag": 1}'),
        ],
    )

    result = ToolArgsMatch().run(ctx)

    assert result.score == 0.5
    assert result.reason is not None and "d was never called" in result.reason


@pytest.mark.parametrize(
    ("mode", "actual", "score"),
    [
        ("strict", ["a", "b"], 1.0),
        ("strict", ["b", "a"], 0.0),
        ("strict", ["a", "x", "b"], 0.0),
        ("strict", ["a"], 0.0),
        ("subsequence", ["a", "b"], 1.0),
        ("subsequence", ["b", "a"], 0.0),
        ("subsequence", ["a", "x", "b"], 1.0),
        ("subsequence", ["a"], 0.0),
        ("set", ["b", "a"], 1.0),
        ("set", ["x", "b", "a"], 1.0),
        ("set", ["b"], 0.0),
    ],
)
def test_e007_trajectory(mode: str, actual: list[str], score: float) -> None:
    ctx = context(expected={"trajectory": ["a", "b"]}, tools=actual)

    assert TrajectoryMatch(mode).run(ctx).score == score  # type: ignore[arg-type]


def test_trajectory_set_counts_repeats_and_default_is_subsequence() -> None:
    ctx = context(expected={"trajectory": ["a", "a"]}, tools=["a"])

    assert TrajectoryMatch("set").run(ctx).score == 0.0
    assert TrajectoryMatch().mode == "subsequence"


def test_empty_trajectory_in_strict_mode_means_no_tools() -> None:
    expected: dict[str, list[str]] = {"trajectory": []}

    assert TrajectoryMatch("strict").run(context(expected=expected)).score == 1.0
    assert TrajectoryMatch("strict").run(context(expected=expected, tools=["a"])).score == 0.0


def test_unknown_trajectory_mode() -> None:
    with pytest.raises(UsageError, match="Unknown trajectory mode"):
        TrajectoryMatch("loose")  # type: ignore[arg-type]


def test_e008_step_budget_catches_a_loop() -> None:
    looping = context(spans=[llm_span(i) for i in range(20)])
    short = context(spans=[llm_span(i) for i in range(5)])

    assert StepBudget(5).run(looping).score == 0.0
    assert StepBudget(5).run(short).score == 1.0


@pytest.mark.parametrize(("seconds", "latency_ms"), [(2.0, 2000), (0.29, 290), (1.1, 1100)])
def test_e009_latency_passes_at_the_limit(seconds: float, latency_ms: int) -> None:
    check = MaxLatency(seconds)

    assert check.run(context(latency_ms=latency_ms)).score == 1.0
    assert check.run(context(latency_ms=latency_ms + 1)).score == 0.0


def test_e009_cost_boundary_and_unknown_cost() -> None:
    check = MaxCost(0.3)

    assert check.run(context(cost=0.1 + 0.2)).score == 1.0
    assert check.run(context(cost=0.300001)).score == 0.0
    unknown = check.run(context(cost=None))
    assert unknown.status == EvalStatus.SKIPPED and unknown.score is None


@pytest.mark.parametrize(
    "build", [lambda: StepBudget(-1), lambda: MaxLatency(-1), lambda: MaxCost(-1)]
)
def test_negative_budgets_are_rejected(build: object) -> None:
    with pytest.raises(UsageError):
        build()  # type: ignore[operator]


def test_threshold_must_be_in_range() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        Contains(threshold=1.5)


def test_e015_custom_plain_function() -> None:
    @evaluator
    def short_answer(ctx: EvalContext) -> bool:
        return len(ctx.output_text) < 10

    @evaluator("half", threshold=0.6, version="7")
    def half(ctx: EvalContext) -> float:
        return 0.5

    assert short_answer.name == "short_answer"
    assert short_answer.run(context("hi")).score == 1.0
    result = half.run(context("hi"))
    assert (half.name, half.version, result.score, result.passed) == ("half", "7", 0.5, False)


def test_custom_function_can_require_a_field_and_return_a_result() -> None:
    @evaluator(required_field="mood")
    def mood(ctx: EvalContext) -> EvalResult:
        return EvalResult(score=0.9, reason="fine")

    assert mood.run(context("x")).status == EvalStatus.SKIPPED
    result = mood.run(context("x", {"mood": "good"}))
    assert (result.score, result.passed) == (0.9, True)


@pytest.mark.parametrize(
    "returned",
    [2.0, -0.1, float("nan"), "great", None, EvalResult(), EvalResult(status=EvalStatus.ERROR)],
)
def test_custom_function_with_a_bad_return_value_is_an_error(returned: object) -> None:
    check = evaluator("bad")(lambda ctx: returned)  # type: ignore[arg-type, return-value]

    result = check.run(context("x"))

    assert result.status == EvalStatus.ERROR and result.score is None


def test_e016_raising_evaluator_is_isolated() -> None:
    class Broken(Evaluator):
        def evaluate(self, ctx: EvalContext) -> EvalResult:
            raise RuntimeError("boom")

    ctx = context("hello", {"contains": ["hello"]})

    results = [check.run(ctx) for check in (Broken(), Contains())]

    assert results[0].status == EvalStatus.ERROR and results[0].score is None
    assert results[0].reason is not None and "RuntimeError: boom" in results[0].reason
    assert results[1].score == 1.0


@pytest.mark.parametrize(
    "check",
    [ExactMatch(), Contains(), JsonSchemaValid(), ToolCalled(), ToolArgsMatch(), TrajectoryMatch()],
)
def test_e017_missing_expected_field_is_skipped(check: Evaluator) -> None:
    result = check.run(context("x", {}))

    assert result.status == EvalStatus.SKIPPED and result.score is None
    assert result.reason is not None and check.required_field in result.reason  # type: ignore[operator]


@pytest.mark.parametrize(
    ("field", "check"),
    [("contains", Contains()), ("tools", ToolCalled()), ("tool_calls", ToolArgsMatch())],
)
def test_empty_expected_list_is_skipped(field: str, check: Evaluator) -> None:
    assert check.run(context("x", {field: []})).status == EvalStatus.SKIPPED


@pytest.mark.parametrize("status", [RunStatus.ERROR, RunStatus.TIMEOUT])
def test_failed_runs_are_skipped_only_when_the_evaluator_applies(status: RunStatus) -> None:
    ctx = context("", {"contains": ["x"]}, status=status)

    applicable = Contains().run(ctx)
    inapplicable = ToolCalled().run(ctx)

    assert applicable.reason == RUN_FAILED_REASON
    assert inapplicable.reason != RUN_FAILED_REASON


def test_default_evaluators_follow_the_dataset_fields() -> None:
    bare = default_evaluators([Case(id="a", input=1)])
    full = default_evaluators(
        [
            Case(id="a", input=1, expected={"contains": ["x"]}),
            Case(id="b", input=1, expected={"tools": ["t"]}),
        ]
    )

    assert [e.name for e in bare] == ["MaxLatency"]
    assert [e.name for e in full] == ["Contains", "ToolCalled", "MaxLatency"]


def evaluator_file(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "my_evaluators.py"
    path.write_text(body, encoding="utf-8")
    return path


def test_load_evaluators_with_a_sibling_import(tmp_path: Path) -> None:
    (tmp_path / "words_for_eval_test.py").write_text("PATTERN = 'ok'\n", encoding="utf-8")
    path = evaluator_file(
        tmp_path,
        "from agentlens.evaluators import Contains, Regex\n"
        "from words_for_eval_test import PATTERN\n"
        "EVALUATORS = [Contains(), Regex(PATTERN)]\n",
    )

    assert [e.name for e in load_evaluators(path)] == ["Contains", "Regex"]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("raise ValueError('nope')", "ValueError: nope"),
        ("def broken(:", "SyntaxError"),
        ("x = 1", "non-empty list named EVALUATORS"),
        ("EVALUATORS = []", "non-empty list named EVALUATORS"),
        ("from agentlens.evaluators import Contains\nEVALUATORS = [Contains]", "not an evaluator"),
        (
            "from agentlens.evaluators import Contains\nEVALUATORS = [Contains(), Contains()]",
            "names must be unique, repeated: Contains",
        ),
    ],
)
def test_load_evaluators_errors(tmp_path: Path, body: str, message: str) -> None:
    with pytest.raises(UsageError, match=message):
        load_evaluators(evaluator_file(tmp_path, body))


def test_load_evaluators_missing_or_not_python(tmp_path: Path) -> None:
    with pytest.raises(UsageError, match="was not found"):
        load_evaluators(tmp_path / "gone.py")
    text = tmp_path / "list.txt"
    text.write_text("x", encoding="utf-8")
    with pytest.raises(UsageError, match="not a Python file"):
        load_evaluators(text)
