"""Read queries shared by the report command and the API."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from agentlens.db import (
    CaseResultRow,
    EvaluationRow,
    ExperimentRow,
    SpanRow,
    get_experiment,
    load_json,
    row_to_span,
)
from agentlens.errors import ExperimentNotFoundError
from agentlens.models import Span
from agentlens.results import ExperimentSummary


def require_experiment(session: Session, name: str) -> ExperimentRow:
    """Return the experiment or raise ``ExperimentNotFoundError``."""
    row = get_experiment(session, name)
    if row is None:
        raise ExperimentNotFoundError(name)
    return row


def list_experiments(session: Session) -> list[ExperimentRow]:
    """All experiments, newest first."""
    query = select(ExperimentRow).order_by(ExperimentRow.started_at.desc(), ExperimentRow.name)
    return list(session.scalars(query))


def parse_summary(row: ExperimentRow) -> ExperimentSummary | None:
    """The stored aggregate, or None while an experiment has none."""
    if row.summary_json is None:
        return None
    return ExperimentSummary.model_validate(load_json(row.summary_json))


def list_case_results(session: Session, experiment_id: str) -> list[CaseResultRow]:
    """Runs of an experiment ordered by case and trial."""
    query = (
        select(CaseResultRow)
        .where(CaseResultRow.experiment_id == experiment_id)
        .order_by(CaseResultRow.case_key, CaseResultRow.trial_idx)
    )
    return list(session.scalars(query))


def evaluations_by_run(session: Session, experiment_id: str) -> dict[str, list[EvaluationRow]]:
    """Evaluations of every run in an experiment, keyed by run id."""
    query = (
        select(EvaluationRow)
        .join(CaseResultRow, CaseResultRow.id == EvaluationRow.case_result_id)
        .where(CaseResultRow.experiment_id == experiment_id)
        .order_by(EvaluationRow.evaluator)
    )
    grouped: dict[str, list[EvaluationRow]] = {}
    for row in session.scalars(query):
        grouped.setdefault(row.case_result_id, []).append(row)
    return grouped


def run_spans(session: Session, case_result_id: str) -> list[Span]:
    """Spans of one run in start order."""
    query = (
        select(SpanRow).where(SpanRow.case_result_id == case_result_id).order_by(SpanRow.started_at)
    )
    return [row_to_span(row) for row in session.scalars(query)]


def run_evaluations(session: Session, case_result_id: str) -> list[EvaluationRow]:
    """Evaluations of one run, ordered by evaluator name."""
    query = (
        select(EvaluationRow)
        .where(EvaluationRow.case_result_id == case_result_id)
        .order_by(EvaluationRow.evaluator)
    )
    return list(session.scalars(query))


def run_failed(status: str, evaluations: list[EvaluationRow]) -> bool:
    """A run failed if the agent did not finish or any evaluator did not pass it."""
    return status != "ok" or any(e.passed is False for e in evaluations)
