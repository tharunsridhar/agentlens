"""Run an agent over a dataset, score every run and store the experiment."""

from __future__ import annotations

import asyncio
import logging
import os
import platform
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from typing import Any

from langchain_core.messages import BaseMessage
from sqlalchemy import Connection, Engine

from agentlens import __version__, config
from agentlens.aggregate import summarize
from agentlens.datasets import Dataset
from agentlens.db import (
    EvaluationRow,
    ExperimentRow,
    delete_experiment,
    get_experiment,
    make_engine,
    run_to_row,
    session_scope,
    span_to_row,
)
from agentlens.errors import UsageError
from agentlens.evaluators import EvalContext, EvalResult, Evaluator
from agentlens.handler import AgentLensHandler
from agentlens.models import (
    Case,
    ExperimentStatus,
    Run,
    RunStatus,
    Span,
    new_id,
    summarize_usage,
)
from agentlens.redact import redact_text, redact_value
from agentlens.results import ExperimentSummary
from agentlens.serialize import dumps, to_jsonable
from agentlens.timeutil import utc_now
from agentlens.writer import MemorySink

logger = logging.getLogger(__name__)

_TRANSIENT_NAMES = (
    "RateLimitError",
    "APIConnectionError",
    "APITimeoutError",
    "InternalServerError",
    "ServiceUnavailableError",
    "OverloadedError",
)
_TRANSIENT_CODES = {408, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class RunOptions:
    """How to execute an experiment.

    Attributes:
        trials: Runs per case.
        concurrency: Most agent runs in flight at once.
        timeout: Seconds allowed for one attempt.
        retries: Extra attempts after a transient error.
        retry_delay: Seconds before the first retry; doubles each time.
        output_key: Key to read from a dict returned by the agent.
        overwrite: Replace an experiment that has the same name.
        redact: Extra redaction applied to every stored string.
    """

    trials: int = 1
    concurrency: int = 4
    timeout: float = 120.0
    retries: int = 2
    retry_delay: float = 0.5
    output_key: str = "output"
    overwrite: bool = False
    redact: Callable[[str], str] | None = None

    def validate(self) -> None:
        """Raise ``UsageError`` for values that make no sense."""
        if self.trials < 1 or self.concurrency < 1:
            raise UsageError("Trials and concurrency must be at least 1.")
        if self.timeout <= 0:
            raise UsageError("Timeout must be greater than 0 seconds.")
        if self.retries < 0 or self.retry_delay < 0:
            raise UsageError("Retries and retry delay cannot be negative.")


@dataclass(frozen=True)
class ExperimentResult:
    """What ``run_experiment`` produced."""

    experiment_id: str
    name: str
    status: ExperimentStatus
    summary: ExperimentSummary


@dataclass
class _Attempt:
    status: RunStatus
    output: Any
    error: str | None
    latency_ms: float
    spans: list[Span]


def is_transient(error: BaseException) -> bool:
    """Whether an error is worth retrying: network trouble, rate limits, server errors."""
    if isinstance(error, ConnectionError):
        return True
    if type(error).__name__ in _TRANSIENT_NAMES:
        return True
    return getattr(error, "status_code", None) in _TRANSIENT_CODES


def extract_output(result: Any, output_key: str = "output") -> Any:
    """Pick the answer out of whatever the agent returned.

    A dict gives ``result[output_key]``, else the content of its last message, else
    itself. A message gives its text.
    """
    if isinstance(result, BaseMessage):
        return _message_text(result)
    if isinstance(result, dict):
        if output_key in result:
            return to_jsonable(result[output_key])
        messages = result.get("messages")
        if isinstance(messages, list) and messages:
            last = messages[-1]
            if isinstance(last, BaseMessage):
                return _message_text(last)
            if isinstance(last, dict):
                return to_jsonable(last.get("content"))
    return to_jsonable(result)


def _message_text(message: BaseMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    parts = [
        block if isinstance(block, str) else str(block.get("text", "")) for block in message.content
    ]
    return "".join(parts)


async def _invoke(agent: Any, case_input: Any, handler: AgentLensHandler) -> Any:
    run_config: Any = {"callbacks": [handler]}
    if hasattr(agent, "ainvoke"):
        return await agent.ainvoke(case_input, config=run_config)
    return await asyncio.to_thread(agent.invoke, case_input, config=run_config)


async def _attempt(
    agent: Any, case: Case, run_id: str, options: RunOptions
) -> tuple[_Attempt, BaseException | None]:
    handler = AgentLensHandler(sink=MemorySink(), case_result_id=run_id, redact=options.redact)
    started = time.perf_counter()
    status, output, error, failure = RunStatus.OK, None, None, None
    deadline = asyncio.timeout(options.timeout)
    try:
        async with deadline:
            result = await _invoke(agent, case.input, handler)
        output = extract_output(result, options.output_key)
    except Exception as exc:
        if deadline.expired():
            status = RunStatus.TIMEOUT
            error = f"timed out after {options.timeout:g} seconds"
        else:
            status, failure = RunStatus.ERROR, exc
            error = f"{type(exc).__name__}: {exc}"
        handler.finalize(error)
    latency = (time.perf_counter() - started) * 1000
    return _Attempt(status, output, error, latency, list(handler.spans)), failure


async def _run_agent(agent: Any, case: Case, run_id: str, options: RunOptions) -> _Attempt:
    for number in range(options.retries + 1):
        attempt, failure = await _attempt(agent, case, run_id, options)
        retry = failure is not None and is_transient(failure) and number < options.retries
        if not retry:
            for span in attempt.spans:
                if span.parent_span_id is None:
                    span.attributes["attempts"] = number + 1
            return attempt
        logger.info("case %s: transient error, retrying (%s)", case.id, attempt.error)
        await asyncio.sleep(options.retry_delay * 2**number)
    raise AssertionError("unreachable")


class _Recorder:
    """Run one case, score it and write everything in one transaction."""

    def __init__(
        self,
        connection: Connection,
        experiment_id: str,
        agent: Any,
        evaluators: list[Evaluator],
        options: RunOptions,
    ) -> None:
        self.connection = connection
        self.experiment_id = experiment_id
        self.agent = agent
        self.evaluators = evaluators
        self.options = options
        self.runs: list[Run] = []
        self.evaluations: dict[str, dict[str, EvalResult]] = {}

    async def record(self, case: Case, trial: int) -> None:
        run_id = new_id()
        started = utc_now()
        attempt = await _run_agent(self.agent, case, run_id, self.options)
        ended = utc_now()
        usage = summarize_usage(attempt.spans)
        context = EvalContext(
            case=case,
            output=attempt.output,
            spans=attempt.spans,
            latency_ms=attempt.latency_ms,
            cost=None if usage.cost_partial else usage.total_cost,
            status=attempt.status,
        )
        results = {e.name: await asyncio.to_thread(e.run, context) for e in self.evaluators}
        hook = self.options.redact
        run = Run(
            id=run_id,
            experiment_id=self.experiment_id,
            case_key=case.id,
            trial_idx=trial,
            status=attempt.status,
            input=redact_value(to_jsonable(case.input), hook),
            expected=redact_value(to_jsonable(case.expected), hook),
            output=redact_value(attempt.output, hook),
            error=None if attempt.error is None else redact_text(attempt.error, hook),
            started_at=started,
            ended_at=ended,
            latency_ms=round(attempt.latency_ms),
            total_tokens=usage.total_tokens,
            total_cost=usage.total_cost,
            cost_partial=usage.cost_partial,
            tags=case.tags,
        )
        self._save(run, attempt.spans, results)

    def _save(self, run: Run, spans: list[Span], results: dict[str, EvalResult]) -> None:
        hook = self.options.redact
        with session_scope(self.connection) as session:
            session.add(run_to_row(run))
            session.add_all(span_to_row(span) for span in spans)
            for evaluator in self.evaluators:
                result = results[evaluator.name]
                details = redact_value(to_jsonable(result.details), hook)
                session.add(
                    EvaluationRow(
                        id=new_id(),
                        case_result_id=run.id,
                        evaluator=evaluator.name,
                        evaluator_version=evaluator.version,
                        score=result.score,
                        passed=result.passed,
                        status=result.status.value,
                        reason=None if result.reason is None else redact_text(result.reason, hook),
                        details_json=None if details is None else dumps(details),
                        judge_model=result.judge_model,
                        raw_score=result.raw_score,
                        created_at=utc_now(),
                    )
                )
        self.runs.append(run)
        self.evaluations[run.id] = results

    def summary(self) -> ExperimentSummary:
        thresholds = {e.name: e.threshold for e in self.evaluators}
        return summarize(self.runs, self.evaluations, thresholds)


def git_sha() -> str | None:
    """The commit of the current directory, or None outside a git repository."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None if done.returncode == 0 else None


def library_versions() -> dict[str, str]:
    """Versions recorded with every experiment so it can be reproduced."""
    versions = {"python": platform.python_version(), "agentlens": __version__}
    for package in ("langchain", "langchain-core", "langgraph"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return versions


def _check_inputs(name: str, evaluators: list[Evaluator], options: RunOptions) -> None:
    options.validate()
    if not name.strip() or "/" in name or "\\" in name:
        raise UsageError("Experiment names cannot be empty or contain slashes.")
    if not evaluators:
        raise UsageError("No evaluators to run. Define at least one in EVALUATORS.")
    names = [e.name for e in evaluators]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise UsageError(
            f"Evaluator names must be unique. Repeated: {', '.join(duplicates)}. "
            "Pass name=... to one of them."
        )
    for evaluator in evaluators:
        evaluator.prepare()


def _create_experiment(
    engine: Engine,
    name: str,
    dataset: Dataset,
    evaluators: list[Evaluator],
    options: RunOptions,
    extra_config: dict[str, Any],
) -> str:
    snapshot = {
        **extra_config,
        "dataset_path": str(dataset.path),
        "trials": options.trials,
        "concurrency": options.concurrency,
        "timeout": options.timeout,
        "retries": options.retries,
        "output_key": options.output_key,
        "agent_model": os.environ.get("AGENTLENS_AGENT_MODEL") or None,
        "judge_model": config.judge_model_spec(),
        "evaluators": [
            {
                "name": e.name,
                "type": type(e).__name__,
                "version": e.version,
                "threshold": e.threshold,
            }
            for e in evaluators
        ],
    }
    experiment_id = new_id()
    with session_scope(engine) as session:
        existing = get_experiment(session, name)
        if existing is not None:
            if not options.overwrite:
                raise UsageError(
                    f"An experiment named '{name}' already exists. "
                    "Pick another name or pass --overwrite."
                )
            delete_experiment(session, existing.id)
            session.flush()
        session.add(
            ExperimentRow(
                id=experiment_id,
                name=name,
                status=ExperimentStatus.RUNNING.value,
                dataset_name=dataset.name,
                dataset_hash=dataset.hash,
                config_json=dumps(redact_value(to_jsonable(snapshot), options.redact)),
                git_sha=git_sha(),
                versions_json=dumps(library_versions()),
                started_at=utc_now(),
            )
        )
    return experiment_id


def _finish(
    engine: Engine, experiment_id: str, status: ExperimentStatus, summary: ExperimentSummary
) -> None:
    with session_scope(engine) as session:
        row = session.get(ExperimentRow, experiment_id)
        if row is None:
            return
        row.status = status.value
        row.finished_at = utc_now()
        row.summary_json = summary.model_dump_json()


async def arun_experiment(
    agent: Any,
    dataset: Dataset,
    name: str,
    evaluators: list[Evaluator],
    *,
    options: RunOptions | None = None,
    db_path: str | os.PathLike[str] | None = None,
    extra_config: dict[str, Any] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> ExperimentResult:
    """Run every case ``options.trials`` times and store the scored experiment.

    Args:
        agent: Compiled LangGraph app, or anything with ``invoke`` or ``ainvoke``.
        dataset: Cases to run.
        name: Unique experiment name.
        evaluators: Scorers applied to each run.
        options: Execution settings.
        db_path: SQLite file. Defaults to ``AGENTLENS_DB``.
        extra_config: Extra values for the reproducibility snapshot.
        on_progress: Called with (finished runs, total runs).

    Raises:
        UsageError: Bad settings, unusable evaluator or duplicate experiment name. Raised
            before any case runs.
    """
    options = options or RunOptions()
    _check_inputs(name, evaluators, options)
    engine = make_engine(db_path)
    try:
        experiment_id = _create_experiment(
            engine, name, dataset, evaluators, options, extra_config or {}
        )
        # One connection for all writes; every save happens on the event loop thread.
        with engine.connect() as connection:
            recorder = _Recorder(connection, experiment_id, agent, evaluators, options)
            try:
                await _run_all(recorder, dataset, options, on_progress)
            except BaseException as exc:
                interrupted = isinstance(exc, asyncio.CancelledError | KeyboardInterrupt)
                status = ExperimentStatus.INTERRUPTED if interrupted else ExperimentStatus.FAILED
                _finish(engine, experiment_id, status, recorder.summary())
                raise
        summary = recorder.summary()
        _finish(engine, experiment_id, ExperimentStatus.COMPLETED, summary)
    finally:
        engine.dispose()
    return ExperimentResult(experiment_id, name, ExperimentStatus.COMPLETED, summary)


async def _run_all(
    recorder: _Recorder,
    dataset: Dataset,
    options: RunOptions,
    on_progress: Callable[[int, int], None] | None,
) -> None:
    """Run every (case, trial) pair, cancelling the rest if one fails unexpectedly."""
    jobs = [(case, trial) for case in dataset.cases for trial in range(options.trials)]
    gate = asyncio.Semaphore(options.concurrency)

    async def one(case: Case, trial: int) -> None:
        async with gate:
            await recorder.record(case, trial)
        if on_progress:
            on_progress(len(recorder.runs), len(jobs))

    tasks = [asyncio.create_task(one(case, trial)) for case, trial in jobs]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def run_experiment(
    agent: Any,
    dataset: Dataset,
    name: str,
    evaluators: list[Evaluator],
    *,
    options: RunOptions | None = None,
    db_path: str | os.PathLike[str] | None = None,
    extra_config: dict[str, Any] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> ExperimentResult:
    """Blocking version of ``arun_experiment``."""
    return asyncio.run(
        arun_experiment(
            agent,
            dataset,
            name,
            evaluators,
            options=options,
            db_path=db_path,
            extra_config=extra_config,
            on_progress=on_progress,
        )
    )
