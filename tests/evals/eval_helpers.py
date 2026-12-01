"""Builders shared by the evaluation tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import Engine

from agentlens.db import EvaluationRow, ExperimentRow, run_to_row, session_scope
from agentlens.evaluators import RUN_FAILED_REASON, EvalContext, EvalResult, EvalStatus
from agentlens.models import Case, Run, RunStatus, Span, SpanKind, new_id

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "datasets"
START = datetime(2026, 1, 1, tzinfo=UTC)


def tool_span(name: str, args: Any = None, offset: int = 0) -> Span:
    return Span(
        case_result_id="run-1",
        name=name,
        kind=SpanKind.TOOL,
        started_at=START + timedelta(milliseconds=offset),
        input=args,
    )


def llm_span(offset: int = 0) -> Span:
    return Span(
        case_result_id="run-1",
        name="model",
        kind=SpanKind.LLM,
        started_at=START + timedelta(milliseconds=offset),
    )


def context(
    output: Any = "",
    expected: dict[str, Any] | None = None,
    tools: Sequence[str | tuple[str, Any]] = (),
    **kwargs: Any,
) -> EvalContext:
    """An ``EvalContext`` whose tool spans start in the given order."""
    spans = []
    for index, item in enumerate(tools):
        name, args = item if isinstance(item, tuple) else (item, {})
        spans.append(tool_span(name, args, index))
    kwargs.setdefault("spans", spans)
    case = Case(id="case-1", input={"question": "q"}, expected=expected)
    return EvalContext(case=case, output=output, **kwargs)


def scored(value: float, threshold: float = 0.5) -> EvalResult:
    return EvalResult(score=value, passed=value >= threshold)


def run_failed() -> EvalResult:
    return EvalResult(status=EvalStatus.SKIPPED, reason=RUN_FAILED_REASON)


def not_applicable() -> EvalResult:
    return EvalResult(status=EvalStatus.SKIPPED, reason="case has no expected 'tools'")


def errored() -> EvalResult:
    return EvalResult(status=EvalStatus.ERROR, reason="judge failed")


def make_run(
    case_key: str,
    trial: int = 0,
    *,
    experiment_id: str = "exp",
    status: RunStatus = RunStatus.OK,
    latency_ms: int = 100,
    tokens: int | None = 10,
    cost: float | None = 0.001,
    partial: bool = False,
) -> Run:
    return Run(
        experiment_id=experiment_id,
        case_key=case_key,
        trial_idx=trial,
        status=status,
        input={"question": case_key},
        started_at=START,
        ended_at=START + timedelta(milliseconds=latency_ms),
        latency_ms=latency_ms,
        total_tokens=tokens,
        total_cost=cost,
        cost_partial=partial,
    )


def seed_experiment(
    engine: Engine,
    name: str,
    scores: Mapping[str, Mapping[str, Sequence[float | EvalResult]]],
    *,
    dataset_hash: str = "hash-1",
    summary: str | None = None,
    status: str = "completed",
    latencies: Mapping[str, int] | None = None,
) -> dict[tuple[str, int], str]:
    """Store ``case key -> evaluator -> one score or result per trial``.

    Returns:
        ``(case key, trial) -> run id``.
    """
    experiment_id = new_id()
    run_ids: dict[tuple[str, int], str] = {}
    with session_scope(engine) as session:
        session.add(
            ExperimentRow(
                id=experiment_id,
                name=name,
                status=status,
                dataset_name="golden",
                dataset_hash=dataset_hash,
                started_at=START,
                summary_json=summary,
            )
        )
        for case_key, by_evaluator in scores.items():
            trials = max(len(v) for v in by_evaluator.values())
            for trial in range(trials):
                results = {
                    evaluator: v if isinstance(v, EvalResult) else scored(v)
                    for evaluator, values in by_evaluator.items()
                    for v in values[trial : trial + 1]
                }
                failed = all(r.reason == RUN_FAILED_REASON for r in results.values())
                run = make_run(
                    case_key,
                    trial,
                    experiment_id=experiment_id,
                    status=RunStatus.ERROR if failed else RunStatus.OK,
                    latency_ms=(latencies or {}).get(case_key, 100),
                )
                run_ids[(case_key, trial)] = run.id
                session.add(run_to_row(run))
                for evaluator, result in results.items():
                    session.add(
                        EvaluationRow(
                            id=new_id(),
                            case_result_id=run.id,
                            evaluator=evaluator,
                            evaluator_version="1",
                            score=result.score,
                            passed=result.passed,
                            status=result.status.value,
                            reason=result.reason,
                            created_at=START,
                        )
                    )
    return run_ids
