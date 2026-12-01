"""Trace a single run of the support agent, without a dataset.

Usage: python -m examples.trace_one_run
"""

from __future__ import annotations

from agentlens import AgentLensHandler, config
from examples.support_agent.graph import app


def main() -> None:
    handler = AgentLensHandler(project="support-agent", run_name="password-question")
    result = app.invoke(
        {"question": "How do I reset my password?"}, config={"callbacks": [handler]}
    )
    handler.flush()
    print(result["output"])
    print(f"Recorded {len(handler.spans)} spans in {config.db_path()}")
    print("Run 'agentlens serve' and open the experiment 'adhoc:support-agent'.")


if __name__ == "__main__":
    main()
