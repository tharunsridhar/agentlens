"""Turn database rows into API responses."""

from __future__ import annotations

from sqlalchemy.orm import Session

from agentlens.api import schemas
from agentlens.db import CaseResultRow, EvaluationRow, ExperimentRow, load_json
from agentlens.models import Span
from agentlens.store import (
    evaluations_by_run,
    list_case_results,
    list_experiments,
    parse_summary,
    require_experiment,
    run_evaluations,
    run_failed,
    run_spans,
)


def _list_item(row: ExperimentRow) -> schemas.ExperimentListItem:
    return schemas.ExperimentListItem(
        name=row.name,
        status=row.status,
        dataset_name=row.dataset_name,
        started_at=row.started_at,
        finished_at=row.finished_at,
        summary=parse_summary(row),
    )


def experiments(session: Session) -> list[schemas.ExperimentListItem]:
    return [_list_item(row) for row in list_experiments(session)]


def experiment_detail(session: Session, name: str) -> schemas.ExperimentDetail:
    row = require_experiment(session, name)
    return schemas.ExperimentDetail(
        **dict(_list_item(row)),
        dataset_hash=row.dataset_hash,
        config=load_json(row.config_json) or {},
        git_sha=row.git_sha,
        versions=load_json(row.versions_json) or {},
    )


def _case_item(row: CaseResultRow, evaluations: list[EvaluationRow]) -> schemas.CaseItem:
    return schemas.CaseItem(
        id=row.id,
        case_key=row.case_key,
        trial_idx=row.trial_idx,
        status=row.status,
        latency_ms=row.latency_ms,
        total_tokens=row.total_tokens,
        total_cost=row.total_cost,
        cost_partial=row.cost_partial,
        tags=load_json(row.tags_json) or [],
        error=row.error,
        failed=run_failed(row.status, evaluations),
        scores=[
            schemas.Score(evaluator=e.evaluator, status=e.status, score=e.score, passed=e.passed)
            for e in evaluations
        ],
    )


def cases(
    session: Session,
    name: str,
    *,
    status: str | None,
    tag: str | None,
    failed: bool | None,
    limit: int,
    offset: int,
) -> schemas.CasePage:
    experiment = require_experiment(session, name)
    evaluations = evaluations_by_run(session, experiment.id)
    items = [
        _case_item(row, evaluations.get(row.id, []))
        for row in list_case_results(session, experiment.id)
    ]
    if status is not None:
        items = [i for i in items if i.status == status]
    if tag is not None:
        items = [i for i in items if tag in i.tags]
    if failed is not None:
        items = [i for i in items if i.failed == failed]
    return schemas.CasePage(total=len(items), items=items[offset : offset + limit])


def span_tree(spans: list[Span]) -> list[schemas.SpanNode]:
    """Nest spans under their parents. Spans whose parent is missing become roots."""
    nodes = {
        s.id: schemas.SpanNode(
            **s.model_dump(exclude={"case_result_id", "kind", "status"}),
            kind=s.kind.value,
            status=s.status.value,
            duration_ms=s.duration_ms,
        )
        for s in spans
    }
    roots = []
    for span in spans:
        parent = nodes.get(span.parent_span_id) if span.parent_span_id else None
        if parent is None or span.parent_span_id == span.id:
            roots.append(nodes[span.id])
        else:
            parent.children.append(nodes[span.id])
    return roots


def run_detail(session: Session, run_id: str) -> schemas.RunDetail | None:
    row = session.get(CaseResultRow, run_id)
    if row is None:
        return None
    experiment = session.get(ExperimentRow, row.experiment_id)
    return schemas.RunDetail(
        id=row.id,
        experiment_name=experiment.name if experiment else "",
        case_key=row.case_key,
        trial_idx=row.trial_idx,
        status=row.status,
        input=load_json(row.input_json),
        expected=load_json(row.expected_json),
        output=load_json(row.output_json),
        error=row.error,
        started_at=row.started_at,
        ended_at=row.ended_at,
        latency_ms=row.latency_ms,
        total_tokens=row.total_tokens,
        total_cost=row.total_cost,
        cost_partial=row.cost_partial,
        tags=load_json(row.tags_json) or [],
        spans=span_tree(run_spans(session, row.id)),
        evaluations=[
            schemas.EvaluationItem(
                evaluator=e.evaluator,
                evaluator_version=e.evaluator_version,
                status=e.status,
                score=e.score,
                passed=e.passed,
                reason=e.reason,
                details=load_json(e.details_json),
                judge_model=e.judge_model,
                raw_score=e.raw_score,
                created_at=e.created_at,
            )
            for e in run_evaluations(session, row.id)
        ],
    )
