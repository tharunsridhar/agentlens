"""A scripted chat model so that tests and examples need no API key or network."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field, PrivateAttr

Responder = Callable[[list[BaseMessage]], str]


def estimate_tokens(text: str) -> int:
    """A rough, deterministic token count: one token per whitespace-separated word."""
    return max(1, len(text.split()))


class FakeChatModel(BaseChatModel):
    """Chat model that returns scripted answers.

    Give either ``responses`` (returned in order, repeating from the start) or a
    ``responder`` function that builds a reply from the input messages.

    Attributes:
        model_name: Reported to callbacks; ``fake-model`` has a price in the price table.
        errors: Exceptions raised by the first calls, one per call, before any reply.
        delay: Seconds to sleep inside each call.
        report_usage: Set False to imitate a provider that returns no token counts.
    """

    model_name: str = "fake-model"
    responses: list[str] = Field(default_factory=lambda: ["ok"])
    responder: Responder | None = None
    errors: list[BaseException] = Field(default_factory=list)
    delay: float = 0.0
    report_usage: bool = True

    _calls: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "agentlens-fake"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_name, "temperature": 0}

    @property
    def calls(self) -> int:
        """How many times the model has been called."""
        return self._calls

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_model_name"] = self.model_name
        return params

    def _reply(self, messages: list[BaseMessage]) -> str:
        index = self._calls
        self._calls += 1
        if index < len(self.errors):
            raise self.errors[index]
        if self.responder is not None:
            return self.responder(messages)
        return self.responses[(index - len(self.errors)) % len(self.responses)]

    def _usage(self, messages: list[BaseMessage], text: str) -> UsageMetadata | None:
        if not self.report_usage:
            return None
        prompt = sum(estimate_tokens(str(m.content)) for m in messages)
        completion = estimate_tokens(text)
        return UsageMetadata(
            input_tokens=prompt,
            output_tokens=completion,
            total_tokens=prompt + completion,
        )

    def _result(self, messages: list[BaseMessage], text: str) -> ChatResult:
        message = AIMessage(
            content=text,
            usage_metadata=self._usage(messages, text),
            response_metadata={"model_name": self.model_name},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.delay:
            time.sleep(self.delay)
        return self._result(messages, self._reply(messages))

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.delay:
            await asyncio.sleep(self.delay)
        return self._result(messages, self._reply(messages))

    def _chunks(self, messages: list[BaseMessage]) -> list[ChatGenerationChunk]:
        text = self._reply(messages)
        words = text.split(" ")
        chunks = []
        for i, word in enumerate(words):
            last = i == len(words) - 1
            piece = word if last else word + " "
            message = AIMessageChunk(
                content=piece,
                usage_metadata=self._usage(messages, text) if last else None,
                response_metadata={"model_name": self.model_name} if last else {},
            )
            chunks.append(ChatGenerationChunk(message=message))
        return chunks

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        if self.delay:
            time.sleep(self.delay)
        for chunk in self._chunks(messages):
            if run_manager:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        if self.delay:
            await asyncio.sleep(self.delay)
        for chunk in self._chunks(messages):
            if run_manager:
                await run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk
