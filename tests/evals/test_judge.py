"""LLM judge with a scripted model, E-011 to E-013."""

from __future__ import annotations

import pytest
from eval_helpers import context
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage

from agentlens.config import JUDGE_ENV
from agentlens.errors import UsageError
from agentlens.evaluators import EvalStatus, LLMJudge, judge
from agentlens.testing import FakeChatModel

GOOD = '{"score": 4, "reasoning": "clear"}'


def judged(*replies: str, scale: int = 5, **kwargs: object) -> tuple[LLMJudge, FakeChatModel]:
    model = FakeChatModel(model_name="fake-judge", responses=list(replies))
    return LLMJudge("Is it helpful?", scale=scale, model=model, **kwargs), model  # type: ignore[arg-type]


def test_e011_valid_json_is_normalized_and_recorded() -> None:
    check, model = judged(GOOD)
    check.prepare()

    result = check.run(context("an answer", {"output": "reference"}))

    assert result.status == EvalStatus.OK
    assert (result.score, result.raw_score, result.passed) == (0.75, 4.0, True)
    assert (result.reason, result.judge_model, model.calls) == ("clear", "fake-judge", 1)


@pytest.mark.parametrize(("raw", "normalized"), [(1, 0.0), (3, 0.5), (5, 1.0)])
def test_normalization(raw: int, normalized: float) -> None:
    check, _ = judged(f'{{"score": {raw}, "reasoning": "r"}}')

    assert check.run(context("x")).score == normalized


def test_code_fences_are_accepted() -> None:
    check, model = judged(f"```json\n{GOOD}\n```")

    assert check.run(context("x")).raw_score == 4.0
    assert model.calls == 1


def test_e012_invalid_json_is_retried_once() -> None:
    check, model = judged("I would say four", GOOD)

    result = check.run(context("x"))

    assert result.score == 0.75
    assert model.calls == 2


def test_e012_two_invalid_replies_give_an_error_not_zero() -> None:
    check, model = judged("nope", "still nope", GOOD)

    result = check.run(context("x"))

    assert result.status == EvalStatus.ERROR
    assert (result.score, result.passed) == (None, None)
    assert result.judge_model == "fake-judge"
    assert result.details == {"replies": ["nope", "still nope"]}
    assert model.calls == 2


@pytest.mark.parametrize(
    ("reply", "problem"),
    [
        ('{"score": 9, "reasoning": "r"}', "outside 1..5"),
        ('{"score": 0, "reasoning": "r"}', "outside 1..5"),
        ('{"score": 4.5, "reasoning": "r"}', "must be an integer"),
        ('{"score": true, "reasoning": "r"}', "must be an integer"),
        ('{"score": 4}', "'reasoning' must be a string"),
        ("[4]", "not a JSON object"),
    ],
)
def test_e013_out_of_range_or_malformed_is_rejected_and_flagged(reply: str, problem: str) -> None:
    check, _ = judged(reply)

    result = check.run(context("x"))

    assert result.status == EvalStatus.ERROR and result.score is None
    assert result.reason is not None and problem in result.reason


def test_model_failure_is_an_error_result() -> None:
    check = LLMJudge("r", model=FakeChatModel(errors=[ConnectionError("down")]))

    result = check.run(context("x"))

    assert result.status == EvalStatus.ERROR
    assert result.reason is not None and "ConnectionError" in result.reason


def test_prompt_carries_rubric_scale_and_delimited_data() -> None:
    seen: list[BaseMessage] = []

    def respond(messages: list[BaseMessage]) -> str:
        seen.extend(messages)
        return GOOD

    check = LLMJudge("Be polite", scale=7, model=FakeChatModel(responder=respond))

    check.run(context("the answer", {"output": "the reference"}))

    system, human = (str(m.content) for m in seen)
    assert "Be polite" in system and "1..7" in system
    assert "<answer>\nthe answer\n</answer>" in human
    assert "<reference>\nthe reference\n</reference>" in human
    assert '"question":"q"' in human


def test_version_changes_with_rubric_and_scale() -> None:
    versions = {LLMJudge("a").version, LLMJudge("b").version, LLMJudge("a", scale=3).version}

    assert len(versions) == 3
    assert LLMJudge("a").version == LLMJudge("a").version


@pytest.mark.parametrize(("rubric", "scale"), [("  ", 5), ("ok", 1)])
def test_bad_settings_are_rejected(rubric: str, scale: int) -> None:
    with pytest.raises(UsageError):
        LLMJudge(rubric, scale=scale)


def test_prepare_without_a_configured_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(JUDGE_ENV, raising=False)

    with pytest.raises(UsageError, match=JUDGE_ENV):
        LLMJudge("r").prepare()


@pytest.mark.parametrize("spec", ["justamodel", "openai:", ":model"])
def test_prepare_with_a_malformed_spec(monkeypatch: pytest.MonkeyPatch, spec: str) -> None:
    monkeypatch.setenv(JUDGE_ENV, spec)

    with pytest.raises(UsageError, match="provider:model"):
        LLMJudge("r").prepare()


def test_prepare_with_an_unknown_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(JUDGE_ENV, "nobody:model-x")

    with pytest.raises(UsageError, match="Could not create the judge model"):
        LLMJudge("r").prepare()


def test_prepare_with_a_missing_provider_package(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(model: str, **kwargs: object) -> BaseChatModel:
        raise ImportError("Initializing ChatX requires the langchain-x package.")

    monkeypatch.setenv(JUDGE_ENV, "groq:model-x")
    monkeypatch.setattr(judge, "init_chat_model", missing)

    with pytest.raises(UsageError, match=r"package is not installed.*langchain-x"):
        LLMJudge("r").prepare()


def test_prepare_builds_the_model_once_at_temperature_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    def build(model: str, **kwargs: object) -> BaseChatModel:
        calls.append((model, kwargs))
        return FakeChatModel(responses=[GOOD])

    monkeypatch.setenv(JUDGE_ENV, "ollama:llama3:8b")
    monkeypatch.setattr(judge, "init_chat_model", build)
    check = LLMJudge("r")

    check.prepare()
    result = check.run(context("x"))

    assert calls == [("llama3:8b", {"model_provider": "ollama", "temperature": 0})]
    assert result.judge_model == "ollama:llama3:8b"
