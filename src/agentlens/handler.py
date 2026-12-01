"""LangChain and LangGraph callback handler that turns callback events into spans."""

from __future__ import annotations

import functools
import json
import logging
import os
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar, cast
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import ToolMessage

from agentlens.models import (
    Run,
    RunStatus,
    Span,
    SpanKind,
    SpanStatus,
    new_id,
    summarize_usage,
)
from agentlens.pricing import estimate_cost
from agentlens.redact import RedactHook, redact_value
from agentlens.serialize import MAX_PAYLOAD_BYTES, to_jsonable, truncate_payload
from agentlens.timeutil import utc_now
from agentlens.writer import AdhocRun, Record, SpanSink, get_writer

try:
    from langgraph.errors import GraphBubbleUp

    _CONTROL_FLOW: tuple[type[BaseException], ...] = (GraphBubbleUp,)
except ImportError:  # pragma: no cover - langgraph is a dependency
    _CONTROL_FLOW = ()

logger = logging.getLogger(__name__)

_HIDDEN_TAG = "langsmith:hidden"
# A standalone handler may live as long as the process, so its span history is bounded.
_ADHOC_HISTORY = 10_000

_Callback = TypeVar("_Callback", bound=Callable[..., None])


def _never_raise(method: _Callback) -> _Callback:
    """Log and swallow any error so that tracing can never break the user's agent."""

    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        try:
            method(*args, **kwargs)
        except Exception:
            logger.warning(
                "AgentLens tracing failed in %s; the agent run is unaffected.",
                method.__name__,
                exc_info=True,
            )

    return cast(_Callback, wrapper)


@dataclass(eq=False)
class _Root:
    """One top-level invocation and everything started under it."""

    run_id: UUID
    case_result_id: str
    members: set[UUID] = field(default_factory=set)
    spans: list[Span] = field(default_factory=list)
    attempts: dict[tuple[str | None, str, str], int] = field(default_factory=dict)


@dataclass(eq=False)
class _Open:
    """A span that has started and not yet ended."""

    span: Span
    root: _Root
    tokens: list[str] = field(default_factory=list)
    token_chars: int = 0


class AgentLensHandler(BaseCallbackHandler):
    """Record every step of a LangChain or LangGraph run as spans.

    Pass it in the run config: ``app.invoke(x, config={"callbacks": [handler]})``. The
    same handler works with ``invoke``, ``ainvoke`` and streaming.

    Used on its own, each top-level invocation is saved as one run in an experiment named
    ``adhoc:<project>``. Payloads are scrubbed of API keys and cut at 64 KB before they
    are stored. No method raises into the agent.

    Args:
        project: Groups standalone runs.
        run_name: Prefix of the case key of standalone runs.
        sink: Receives finished spans. Defaults to the shared SQLite writer.
        db_path: SQLite file for the default sink. Defaults to ``AGENTLENS_DB``.
        case_result_id: Attach all spans to this existing run. The caller then saves the
            run record itself, and :meth:`finalize` stops further recording.
        redact: Extra function applied to every stored string.
    """

    # Run callbacks directly in the event loop so that span order matches execution order.
    run_inline = True

    def __init__(
        self,
        project: str = "default",
        run_name: str | None = None,
        *,
        sink: SpanSink | None = None,
        db_path: str | os.PathLike[str] | None = None,
        case_result_id: str | None = None,
        redact: RedactHook | None = None,
    ) -> None:
        super().__init__()
        self.project = project
        self.run_name = run_name
        self.case_result_id = case_result_id
        self._sink = sink
        self._db_path = db_path
        self._redact = redact
        self._lock = threading.RLock()
        self._open: dict[UUID, _Open] = {}
        # Every run id of an unfinished root, mapped to the span its children hang under.
        self._known: dict[UUID, tuple[str | None, _Root]] = {}
        self._finished: deque[Span] = deque(
            maxlen=None if case_result_id is not None else _ADHOC_HISTORY
        )
        self._closed = False

    # -- public API ---------------------------------------------------------------

    @property
    def spans(self) -> list[Span]:
        """Finished spans in the order they started, redacted and truncated.

        A standalone handler keeps only the most recent 10,000.
        """
        with self._lock:
            return sorted(self._finished, key=lambda s: s.started_at)

    def flush(self) -> None:
        """Wait until finished spans are stored."""
        try:
            if self._sink is not None:
                self._sink.flush()
        except Exception:
            logger.warning("AgentLens could not flush spans.", exc_info=True)

    def finalize(self, error: str) -> None:
        """Close every span that is still open, marking it as failed.

        Call this when a run is cancelled or times out. A handler bound to a
        ``case_result_id`` ignores any callback that arrives afterwards.
        """
        try:
            with self._lock:
                if self.case_result_id is not None:
                    self._closed = True
                # Children started after their parents, so close them first.
                pending = list(reversed(self._open))
            for run_id in pending:
                self._finish(run_id, error=error)
        except Exception:
            logger.warning("AgentLens could not finalize open spans.", exc_info=True)

    # -- chain callbacks ----------------------------------------------------------

    @_never_raise
    def on_chain_start(
        self,
        serialized: dict[str, Any] | None = None,
        inputs: Any = None,
        *,
        run_id: UUID | None = None,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = _name(serialized, kwargs, "chain")
        metadata = metadata or {}
        if tags and _HIDDEN_TAG in tags and parent_run_id is not None:
            self._alias(run_id, parent_run_id)
            return
        kind = SpanKind.NODE if metadata.get("langgraph_node") == name else SpanKind.CHAIN
        self._start(run_id, parent_run_id, name, kind, inputs, _attributes(tags, metadata))

    @_never_raise
    def on_chain_end(
        self, outputs: Any = None, *, run_id: UUID | None = None, **kwargs: Any
    ) -> None:
        self._finish(run_id, output=outputs)

    @_never_raise
    def on_chain_error(
        self, error: BaseException | None = None, *, run_id: UUID | None = None, **kwargs: Any
    ) -> None:
        self._fail(run_id, error)

    # -- LLM callbacks ------------------------------------------------------------

    @_never_raise
    def on_chat_model_start(
        self,
        serialized: dict[str, Any] | None = None,
        messages: Any = None,
        *,
        run_id: UUID | None = None,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(messages, list) and len(messages) == 1:
            messages = messages[0]
        self._start_llm(serialized, messages, run_id, parent_run_id, tags, metadata, kwargs)

    @_never_raise
    def on_llm_start(
        self,
        serialized: dict[str, Any] | None = None,
        prompts: Any = None,
        *,
        run_id: UUID | None = None,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(prompts, list) and len(prompts) == 1:
            prompts = prompts[0]
        self._start_llm(serialized, prompts, run_id, parent_run_id, tags, metadata, kwargs)

    @_never_raise
    def on_llm_new_token(
        self, token: Any = "", *, run_id: UUID | None = None, **kwargs: Any
    ) -> None:
        with self._lock:
            entry = self._open.get(run_id) if run_id is not None else None
            if entry is None:
                return
            attributes = entry.span.attributes
            if "streaming" not in attributes:
                attributes["streaming"] = True
                elapsed = utc_now() - entry.span.started_at
                attributes["first_token_ms"] = round(elapsed.total_seconds() * 1000, 3)
            # Kept only to show partial output if the stream fails.
            if isinstance(token, str) and entry.token_chars < MAX_PAYLOAD_BYTES:
                entry.tokens.append(token)
                entry.token_chars += len(token)

    @_never_raise
    def on_llm_end(
        self, response: Any = None, *, run_id: UUID | None = None, **kwargs: Any
    ) -> None:
        with self._lock:
            entry = self._open.get(run_id) if run_id is not None else None
            requested = entry.span.model if entry else None
        reply = _read_response(response)
        model = reply.model or requested
        self._finish(
            run_id,
            output=reply.output,
            model=model,
            prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens,
            cost=estimate_cost(model, reply.prompt_tokens, reply.completion_tokens),
            attributes={"partial": True} if reply.output is None else None,
        )

    @_never_raise
    def on_llm_error(
        self, error: BaseException | None = None, *, run_id: UUID | None = None, **kwargs: Any
    ) -> None:
        with self._lock:
            entry = self._open.get(run_id) if run_id is not None else None
            partial = "".join(entry.tokens) if entry else ""
        self._fail(run_id, error, output=partial or None)

    # -- tool callbacks -----------------------------------------------------------

    @_never_raise
    def on_tool_start(
        self,
        serialized: dict[str, Any] | None = None,
        input_str: Any = None,
        *,
        run_id: UUID | None = None,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        attributes = _attributes(tags, metadata or {})
        if kwargs.get("tool_call_id"):
            attributes["tool_call_id"] = kwargs["tool_call_id"]
        self._start(
            run_id,
            parent_run_id,
            _name(serialized, kwargs, "tool"),
            SpanKind.TOOL,
            input_str if inputs is None else inputs,
            attributes,
        )

    @_never_raise
    def on_tool_end(self, output: Any = None, *, run_id: UUID | None = None, **kwargs: Any) -> None:
        if isinstance(output, ToolMessage):
            failed = output.status == "error"
            self._finish(
                run_id,
                output=output.content,
                error=str(output.content) if failed else None,
                attributes={"tool_call_id": output.tool_call_id},
            )
            return
        self._finish(run_id, output=output)

    @_never_raise
    def on_tool_error(
        self, error: BaseException | None = None, *, run_id: UUID | None = None, **kwargs: Any
    ) -> None:
        self._fail(run_id, error)

    # -- retriever callbacks ------------------------------------------------------

    @_never_raise
    def on_retriever_start(
        self,
        serialized: dict[str, Any] | None = None,
        query: Any = None,
        *,
        run_id: UUID | None = None,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._start(
            run_id,
            parent_run_id,
            _name(serialized, kwargs, "retriever"),
            SpanKind.RETRIEVER,
            query,
            _attributes(tags, metadata or {}),
        )

    @_never_raise
    def on_retriever_end(
        self, documents: Any = None, *, run_id: UUID | None = None, **kwargs: Any
    ) -> None:
        self._finish(run_id, output=documents)

    @_never_raise
    def on_retriever_error(
        self, error: BaseException | None = None, *, run_id: UUID | None = None, **kwargs: Any
    ) -> None:
        self._fail(run_id, error)

    @_never_raise
    def on_retry(self, retry_state: Any = None, *, run_id: UUID | None = None, **kw: Any) -> None:
        with self._lock:
            entry = self._open.get(run_id) if run_id is not None else None
            if entry is not None:
                retries = entry.span.attributes.get("retries", 0)
                entry.span.attributes["retries"] = retries + 1

    # -- internals ----------------------------------------------------------------

    def _alias(self, run_id: UUID | None, parent_run_id: UUID) -> None:
        """Skip a hidden step: its children attach to its parent."""
        with self._lock:
            parent = self._known.get(parent_run_id)
            if run_id is None or parent is None:
                return
            self._known[run_id] = parent
            parent[1].members.add(run_id)

    def _start_llm(
        self,
        serialized: dict[str, Any] | None,
        payload: Any,
        run_id: UUID | None,
        parent_run_id: UUID | None,
        tags: list[str] | None,
        metadata: dict[str, Any] | None,
        kwargs: dict[str, Any],
    ) -> None:
        metadata = metadata or {}
        params = kwargs.get("invocation_params") or {}
        model = metadata.get("ls_model_name") or params.get("model") or params.get("model_name")
        attributes = _attributes(tags, metadata)
        if params:
            attributes["params"] = params
        self._start(
            run_id,
            parent_run_id,
            _name(serialized, kwargs, str(model or "llm")),
            SpanKind.LLM,
            payload,
            attributes,
            model=str(model) if model else None,
        )

    def _start(
        self,
        run_id: UUID | None,
        parent_run_id: UUID | None,
        name: str,
        kind: SpanKind,
        payload: Any,
        attributes: dict[str, Any],
        model: str | None = None,
    ) -> None:
        if run_id is None or self._closed:
            return
        started_at = utc_now()
        data, truncated = self._clean(payload)
        attributes = self._clean_attributes(attributes)
        if truncated:
            attributes["truncated"] = True
        with self._lock:
            if self._closed:
                return
            parent = self._known.get(parent_run_id) if parent_run_id is not None else None
            if parent is None:
                parent_span_id = None
                root = _Root(run_id=run_id, case_result_id=self.case_result_id or new_id())
            else:
                parent_span_id, root = parent
            if kind == SpanKind.NODE and parent_run_id is not None:
                above = self._open.get(parent_run_id)
                # A runnable wrapped inside its own node is not a second node.
                if above and above.span.kind == SpanKind.NODE and above.span.name == name:
                    kind = SpanKind.CHAIN
            if kind == SpanKind.NODE:
                task = str(attributes.get("langgraph_checkpoint_ns", ""))
                key = (parent_span_id, name, task)
                attempt = root.attempts[key] = root.attempts.get(key, 0) + 1
                if task and attempt > 1:
                    attributes["attempt"] = attempt
            span = Span(
                case_result_id=root.case_result_id,
                parent_span_id=parent_span_id,
                name=name,
                kind=kind,
                started_at=started_at,
                input=data,
                model=model,
                attributes=attributes,
            )
            self._open[run_id] = _Open(span=span, root=root)
            self._known[run_id] = (span.id, root)
            root.members.add(run_id)

    def _fail(self, run_id: UUID | None, error: BaseException | None, output: Any = None) -> None:
        if error is not None and isinstance(error, _CONTROL_FLOW):
            # Interrupts and parent commands are how LangGraph steers a run, not failures.
            self._finish(run_id, output=output, attributes={"interrupted": type(error).__name__})
            return
        if error is None:
            self._finish(run_id, output=output, error="unknown error")
            return
        kind = type(error).__name__
        self._finish(
            run_id,
            output=output,
            error=f"{kind}: {error}",
            attributes={"error_type": kind},
        )

    def _finish(
        self,
        run_id: UUID | None,
        *,
        output: Any = None,
        error: str | None = None,
        model: str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        cost: float | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        if run_id is None:
            return
        ended_at = utc_now()
        with self._lock:
            entry = self._open.pop(run_id, None)
        if entry is None:
            return
        span = entry.span
        try:
            span.ended_at = ended_at
            if model:
                span.model = model
            span.prompt_tokens = prompt_tokens
            span.completion_tokens = completion_tokens
            span.cost = cost
            if attributes:
                span.attributes.update(self._clean_attributes(attributes))
            span.output, output_cut = self._clean(output)
            error_cut = False
            if error is not None:
                span.status = SpanStatus.ERROR
                span.error, error_cut = self._clean(error)
            if output_cut or error_cut:
                span.attributes["truncated"] = True
        except Exception:
            # Keep the span, without the payload that could not be processed safely.
            logger.warning("AgentLens could not process a span payload.", exc_info=True)
            span.output = None
            span.error = None
            if error is not None:
                span.status = SpanStatus.ERROR
            span.attributes["partial"] = True
        self._record(run_id, entry)

    def _record(self, run_id: UUID, entry: _Open) -> None:
        root = entry.root
        with self._lock:
            self._finished.append(entry.span)
            root.spans.append(entry.span)
        self._emit(entry.span)
        if run_id != root.run_id:
            return
        with self._lock:
            orphans = [member for member in root.members if member in self._open]
            orphans.sort(key=lambda member: self._open[member].span.started_at, reverse=True)
        for orphan in orphans:
            self._finish(orphan, error="span did not finish before its run ended")
        with self._lock:
            for member in root.members:
                self._known.pop(member, None)
        if self.case_result_id is None:
            self._emit(self._adhoc_run(root, entry.span))

    def _adhoc_run(self, root: _Root, span: Span) -> AdhocRun:
        usage = summarize_usage(root.spans)
        ended_at = span.ended_at or utc_now()
        run = Run(
            id=root.case_result_id,
            experiment_id="",
            case_key=f"{self.run_name or 'run'}-{root.case_result_id[:13]}",
            status=RunStatus.OK if span.status == SpanStatus.OK else RunStatus.ERROR,
            input=span.input,
            output=span.output,
            error=span.error,
            started_at=span.started_at,
            ended_at=ended_at,
            latency_ms=round((ended_at - span.started_at).total_seconds() * 1000),
            total_tokens=usage.total_tokens,
            total_cost=usage.total_cost,
            cost_partial=usage.cost_partial,
        )
        return AdhocRun(experiment_name=f"adhoc:{self.project}", project=self.project, run=run)

    def _emit(self, item: Record) -> None:
        try:
            if self._sink is None:
                self._sink = get_writer(self._db_path)
            self._sink.write(item)
        except Exception:
            logger.warning("AgentLens could not save a trace record.", exc_info=True)

    def _clean(self, value: Any) -> tuple[Any, bool]:
        """Make a payload JSON-safe, remove secrets, then cap its size."""
        if value is None:
            return None, False
        data = redact_value(to_jsonable(value), self._redact)
        if _fits(data):
            return data, False
        return truncate_payload(data)

    def _clean_attributes(self, attributes: dict[str, Any]) -> dict[str, Any]:
        cleaned: dict[str, Any] = redact_value(to_jsonable(attributes), self._redact)
        if _fits(cleaned):
            return cleaned
        for key, value in list(cleaned.items()):
            cleaned[key], cut = truncate_payload(value)
            if cut:
                cleaned["truncated"] = True
        return cleaned


def _fits(data: Any) -> bool:
    """Whether a JSON-safe value is within the payload limit, checked cheaply."""
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    # A character is at most four bytes, so most payloads need no encoding.
    if len(text) * 4 <= MAX_PAYLOAD_BYTES:
        return True
    return len(text.encode("utf-8", "replace")) <= MAX_PAYLOAD_BYTES


def _name(serialized: dict[str, Any] | None, kwargs: dict[str, Any], default: str) -> str:
    name = kwargs.get("name")
    if not name and isinstance(serialized, dict):
        name = serialized.get("name")
        if not name and serialized.get("id"):
            name = serialized["id"][-1]
    return str(name) if name else default


def _attributes(tags: list[str] | None, metadata: dict[str, Any]) -> dict[str, Any]:
    attributes: dict[str, Any] = {
        key: metadata[key]
        for key in ("langgraph_node", "langgraph_step", "langgraph_checkpoint_ns")
        if key in metadata
    }
    if tags:
        attributes["tags"] = list(tags)
    return attributes


@dataclass(frozen=True)
class _Reply:
    output: Any = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    model: str | None = None


def _count(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _read_response(response: Any) -> _Reply:
    """Pull text, token usage and model name out of an ``LLMResult``.

    Anything missing stays None; unknown token counts are never reported as zero.
    """
    generations = getattr(response, "generations", None)
    first = generations[0] if isinstance(generations, list) and generations else []
    llm_output = _mapping(getattr(response, "llm_output", None))
    outputs: list[Any] = []
    usage: dict[str, Any] = {}
    metadata: dict[str, Any] = {}
    for generation in first:
        message = getattr(generation, "message", None)
        outputs.append(message if message is not None else getattr(generation, "text", None))
        usage = usage or _mapping(getattr(message, "usage_metadata", None))
        metadata = metadata or _mapping(getattr(message, "response_metadata", None))
    if not usage:
        for source in (llm_output, metadata):
            usage = _mapping(source.get("token_usage") or source.get("usage"))
            if usage:
                break
    model = (
        metadata.get("model_name")
        or metadata.get("model")
        or llm_output.get("model_name")
        or llm_output.get("model")
    )
    return _Reply(
        output=outputs[0] if len(outputs) == 1 else (outputs or None),
        prompt_tokens=_count(usage.get("input_tokens", usage.get("prompt_tokens"))),
        completion_tokens=_count(usage.get("output_tokens", usage.get("completion_tokens"))),
        model=str(model) if model else None,
    )
