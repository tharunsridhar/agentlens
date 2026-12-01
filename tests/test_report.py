"""Reports for single traced runs, which have no aggregate."""

from __future__ import annotations

from pathlib import Path

from agentlens import AgentLensHandler
from agentlens.db import make_engine
from agentlens.report import build_report, to_markdown
from agentlens.writer import close_all_writers
from examples.support_agent.graph import app


def test_report_lists_single_traced_runs(db_file: Path) -> None:
    handler = AgentLensHandler(project="demo", run_name="first")
    app.invoke({"question": "How do I reset my password?"}, config={"callbacks": [handler]})
    handler.flush()
    close_all_writers()

    engine = make_engine(db_file)
    data = build_report(engine, "adhoc:demo")
    engine.dispose()
    assert data["summary"] is None
    assert len(data["runs"]) == 1
    text = to_markdown(data)
    assert "## Traced runs" in text and "first" in text
    assert "none (single traced runs)" in text
