"""SQLite storage through the SQLAlchemy 2.0 ORM."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Boolean,
    Connection,
    Engine,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    delete,
    event,
    select,
)
from sqlalchemy.engine import Dialect
from sqlalchemy.engine.interfaces import DBAPIConnection
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import ConnectionPoolEntry, NullPool
from sqlalchemy.types import TypeDecorator

from agentlens import config
from agentlens.errors import UsageError
from agentlens.models import Run, Span, SpanKind, SpanStatus
from agentlens.serialize import dumps

SCHEMA_VERSION = 1


class IsoDateTime(TypeDecorator[datetime]):
    """Timezone-aware UTC datetime stored as an ISO 8601 string."""

    impl = String(40)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> str | None:
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("Timestamps must be timezone-aware.")
        return value.astimezone(UTC).isoformat(timespec="microseconds")

    def process_result_value(self, value: Any, dialect: Dialect) -> datetime | None:
        return None if value is None else datetime.fromisoformat(value)


class Base(DeclarativeBase):
    """Declarative base for all tables."""


class ExperimentRow(Base):
    __tablename__ = "experiment"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(Text, unique=True)
    status: Mapped[str] = mapped_column(String(16))
    dataset_name: Mapped[str] = mapped_column(Text, default="")
    dataset_hash: Mapped[str] = mapped_column(String(64), default="")
    config_json: Mapped[str] = mapped_column(Text, default="{}")
    git_sha: Mapped[str | None] = mapped_column(String(64), nullable=True)
    versions_json: Mapped[str] = mapped_column(Text, default="{}")
    started_at: Mapped[datetime] = mapped_column(IsoDateTime)
    finished_at: Mapped[datetime | None] = mapped_column(IsoDateTime, nullable=True)
    summary_json: Mapped[str | None] = mapped_column(Text, nullable=True)


class CaseResultRow(Base):
    __tablename__ = "case_result"
    __table_args__ = (
        UniqueConstraint("experiment_id", "case_key", "trial_idx"),
        Index("ix_case_result_experiment_case", "experiment_id", "case_key"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiment.id"))
    case_key: Mapped[str] = mapped_column(Text)
    trial_idx: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16))
    input_json: Mapped[str] = mapped_column(Text)
    expected_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    output_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(IsoDateTime)
    ended_at: Mapped[datetime] = mapped_column(IsoDateTime)
    latency_ms: Mapped[int] = mapped_column(Integer)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_cost: Mapped[float | None] = mapped_column(Float, nullable=True)
    cost_partial: Mapped[bool] = mapped_column(Boolean, default=False)
    tags_json: Mapped[str] = mapped_column(Text, default="[]")


class SpanRow(Base):
    __tablename__ = "span"
    __table_args__ = (Index("ix_span_case_started", "case_result_id", "started_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    case_result_id: Mapped[str] = mapped_column(ForeignKey("case_result.id"))
    parent_span_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    name: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(String(16))
    started_at: Mapped[datetime] = mapped_column(IsoDateTime)
    ended_at: Mapped[datetime | None] = mapped_column(IsoDateTime, nullable=True)
    status: Mapped[str] = mapped_column(String(8))
    input_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    output_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    model: Mapped[str | None] = mapped_column(Text, nullable=True)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost: Mapped[float | None] = mapped_column(Float, nullable=True)
    attributes_json: Mapped[str] = mapped_column(Text, default="{}")


class EvaluationRow(Base):
    __tablename__ = "evaluation"
    __table_args__ = (Index("ix_evaluation_case_evaluator", "case_result_id", "evaluator"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    case_result_id: Mapped[str] = mapped_column(ForeignKey("case_result.id"))
    evaluator: Mapped[str] = mapped_column(Text)
    evaluator_version: Mapped[str] = mapped_column(Text)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    passed: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    status: Mapped[str] = mapped_column(String(8))
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    details_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    judge_model: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(IsoDateTime)


def _set_pragmas(connection: DBAPIConnection, _record: ConnectionPoolEntry) -> None:
    cursor = connection.cursor()
    cursor.execute("PRAGMA busy_timeout=10000")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.close()


def make_engine(path: str | os.PathLike[str] | None = None, *, create: bool = True) -> Engine:
    """Open the database and make sure the schema exists.

    Args:
        path: SQLite file. Defaults to ``AGENTLENS_DB`` or ``./agentlens.db``.
        create: Create the file and tables when they are missing.

    Raises:
        UsageError: The file was written by a newer schema version.
    """
    target: Path = config.db_path(path)
    if create:
        target.parent.mkdir(parents=True, exist_ok=True)
    # NullPool closes the file after every session, which Windows needs to delete or move it.
    engine = create_engine(f"sqlite:///{target.as_posix()}", poolclass=NullPool)
    event.listen(engine, "connect", _set_pragmas)
    if create:
        init_db(engine)
    return engine


def init_db(engine: Engine) -> None:
    """Create missing tables and record the schema version."""
    with engine.connect() as conn:
        version = int(conn.exec_driver_sql("PRAGMA user_version").scalar_one())
    if version > SCHEMA_VERSION:
        raise UsageError(
            f"The database uses schema version {version}, newer than this AgentLens "
            f"({SCHEMA_VERSION}). Upgrade AgentLens or point AGENTLENS_DB at another file."
        )
    if version == SCHEMA_VERSION:
        return
    with engine.connect() as conn:
        conn.exec_driver_sql("PRAGMA journal_mode=WAL")
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.exec_driver_sql(f"PRAGMA user_version={SCHEMA_VERSION}")


@contextmanager
def session_scope(bind: Engine | Connection) -> Iterator[Session]:
    """Yield a session that commits on success and rolls back on error.

    Pass an open connection to reuse it. Opening and closing a SQLite file per
    transaction is slow, because closing the last connection checkpoints the journal.
    """
    session = Session(bind, expire_on_commit=False)
    try:
        yield session
        session.commit()
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()


def _json_or_none(value: Any) -> str | None:
    return None if value is None else dumps(value)


def span_to_row(span: Span) -> SpanRow:
    """Convert a span model into its table row."""
    return SpanRow(
        id=span.id,
        case_result_id=span.case_result_id,
        parent_span_id=span.parent_span_id,
        name=span.name,
        kind=span.kind.value,
        started_at=span.started_at,
        ended_at=span.ended_at,
        status=span.status.value,
        input_json=_json_or_none(span.input),
        output_json=_json_or_none(span.output),
        error=span.error,
        model=span.model,
        prompt_tokens=span.prompt_tokens,
        completion_tokens=span.completion_tokens,
        cost=span.cost,
        attributes_json=dumps(span.attributes),
    )


def row_to_span(row: SpanRow) -> Span:
    """Convert a table row back into a span model."""
    return Span(
        id=row.id,
        case_result_id=row.case_result_id,
        parent_span_id=row.parent_span_id,
        name=row.name,
        kind=SpanKind(row.kind),
        started_at=row.started_at,
        ended_at=row.ended_at,
        status=SpanStatus(row.status),
        input=load_json(row.input_json),
        output=load_json(row.output_json),
        error=row.error,
        model=row.model,
        prompt_tokens=row.prompt_tokens,
        completion_tokens=row.completion_tokens,
        cost=row.cost,
        attributes=load_json(row.attributes_json) or {},
    )


def run_to_row(run: Run) -> CaseResultRow:
    """Convert a run model into a ``case_result`` row."""
    return CaseResultRow(
        id=run.id,
        experiment_id=run.experiment_id,
        case_key=run.case_key,
        trial_idx=run.trial_idx,
        status=run.status.value,
        input_json=dumps(run.input),
        expected_json=_json_or_none(run.expected),
        output_json=_json_or_none(run.output),
        error=run.error,
        started_at=run.started_at,
        ended_at=run.ended_at,
        latency_ms=run.latency_ms,
        total_tokens=run.total_tokens,
        total_cost=run.total_cost,
        cost_partial=run.cost_partial,
        tags_json=dumps(run.tags),
    )


def load_json(raw: str | None) -> Any:
    """Parse a stored JSON column."""
    return None if raw is None else json.loads(raw)


def get_experiment(session: Session, name: str) -> ExperimentRow | None:
    """Find an experiment by its unique name."""
    return session.scalar(select(ExperimentRow).where(ExperimentRow.name == name))


def delete_experiment(session: Session, experiment_id: str) -> None:
    """Delete an experiment with its runs, spans and evaluations."""
    run_ids = select(CaseResultRow.id).where(CaseResultRow.experiment_id == experiment_id)
    session.execute(delete(SpanRow).where(SpanRow.case_result_id.in_(run_ids)))
    session.execute(delete(EvaluationRow).where(EvaluationRow.case_result_id.in_(run_ids)))
    session.execute(delete(CaseResultRow).where(CaseResultRow.experiment_id == experiment_id))
    session.execute(delete(ExperimentRow).where(ExperimentRow.id == experiment_id))
