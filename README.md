# AgentLens

Trace every step a LangGraph agent takes, score it against a dataset, and fail CI when a change makes it worse.

[![CI](https://github.com/tharunsridhar/agentlens/actions/workflows/ci.yml/badge.svg)](https://github.com/tharunsridhar/agentlens/actions/workflows/ci.yml) ![python](https://img.shields.io/badge/python-3.11%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

## Demo

70 seconds, captions, no sound.

**[Watch the demo video](https://github.com/tharunsridhar/agentlens/blob/main/docs/demo/agentlens-demo.mp4)** (plays in the browser on GitHub)

Direct file: [agentlens-demo.mp4](https://raw.githubusercontent.com/tharunsridhar/agentlens/main/docs/demo/agentlens-demo.mp4)

![A failed run with the reason and the trace](docs/img/run.png)

## What it does

- **Tracing:** one callback handler records every graph node, model call, tool call and error, with latency, tokens and cost
- **Evaluation:** runs your agent over a JSONL dataset and scores each run with 11 evaluators, including an LLM judge, or your own functions
- **Comparison:** compares two versions case by case with a bootstrap confidence interval, and exits with code 1 on a regression
- **Dashboard:** shows why a case failed and the exact step that explains it
- **Local only:** one SQLite file, no account, no telemetry

## Quick start

Needs Python 3.11+ and, for the dashboard, Node 22.22+ or 24.15+. No API key.

```bash
git clone https://github.com/tharunsridhar/agentlens.git
```

```bash
cd agentlens
```

On Windows, one command sets everything up, runs the demo experiments and opens the server:

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

Then visit http://localhost:8000. The first run takes about 4 minutes, later runs a few seconds.

### Step by step

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

On macOS or Linux use `source .venv/bin/activate` instead.

```bash
pip install -e ".[dev]"
```

Run the sample support agent as it is today, then with a bad prompt change:

```bash
agentlens run --agent examples/support_agent/graph.py:app --dataset examples/support_agent/dataset.jsonl --evaluators examples/support_agent/evaluators.py --name baseline
```

```bash
agentlens run --agent examples/support_agent/graph.py:app_degraded --dataset examples/support_agent/dataset.jsonl --evaluators examples/support_agent/evaluators.py --name degraded
```

```bash
agentlens compare --baseline baseline --candidate degraded --gate Contains,ToolCalled,TrajectoryMatch
```

The last command lists the broken cases and exits with code 1.

Open the dashboard:

```bash
npm --prefix dashboard ci
```

```bash
npm --prefix dashboard run build
```

```bash
agentlens serve
```

Then visit http://localhost:8000.

## Trace your own agent

```python
from agentlens import AgentLensHandler

handler = AgentLensHandler(project="support-agent", run_name="v2-prompt")
result = app.invoke({"question": "How do I reset my password?"}, config={"callbacks": [handler]})
handler.flush()
```

- The run appears in the dashboard under `adhoc:support-agent`
- Tracing never raises into your agent
- Try it with `python -m examples.trace_one_run`

## Evaluate your own agent

Write a dataset, one case per line:

```json
{"id": "pw-reset-01", "input": {"question": "How do I reset my password?"}, "expected": {"contains": ["reset link"], "tools": ["search_kb"]}, "tags": ["account"]}
```

Choose evaluators in a Python file:

```python
from agentlens.evaluators import Contains, LLMJudge, MaxLatency, ToolCalled

EVALUATORS = [
    Contains(threshold=1.0),
    ToolCalled(),
    MaxLatency(seconds=8),
    LLMJudge(rubric="Is the answer accurate, polite and complete?", scale=5),
]
```

Then use `agentlens run --agent your_module:app`.

- The agent is any object with `invoke` or `ainvoke`
- If it returns a dict, the value under `output` is scored (change with `--output-key`), otherwise the last message
- `LLMJudge` needs `AGENTLENS_JUDGE_MODEL=provider:model` and the provider package, for example `pip install -e ".[openai]"`

Full reference: [docs/usage.md](docs/usage.md)

## Try it with a real model

This calls your provider and can cost money. It runs 5 cases with a real agent and a real judge.

```powershell
powershell -ExecutionPolicy Bypass -File .\live.ps1
```

- Asks for `provider:model` (openai, anthropic, groq or ollama) and, if it is not set, the API key
- The key is typed hidden, kept in that process only and never written to disk by the script
- Or read it from a file you already have: add `-KeyFile .env`
- Checks that runs finish, model names and token counts are recorded, the judge ranks a good answer above a bad one and agrees with itself, and no key reached the database
- Writes `docs/live-smoke.md` and saves the traces in the dashboard
- On macOS or Linux: set the key variable, then `python scripts/live_smoke.py --model provider:model`

## Gate pull requests

Copy [examples/ci/agent-eval.yml](examples/ci/agent-eval.yml) into `.github/workflows/`.

| Exit code | Meaning |
|---|---|
| 0 | passed |
| 1 | regression |
| 2 | usage or configuration error |
| 3 | runtime error |

The gate running on GitHub Actions:

- [Passes on the improved agent](https://github.com/tharunsridhar/agentlens/actions/runs/46670098165)
- [Fails on the degraded agent](https://github.com/tharunsridhar/agentlens/actions/runs/46670301364), with exit code 1

The same commands with their full output, run locally: [docs/ci-gate-demo.txt](docs/ci-gate-demo.txt).

## Screenshots

| Experiment and comparison | Experiment list |
|---|---|
| ![Comparison of two experiments](docs/img/experiment.png) | ![List of experiments](docs/img/experiments.png) |

## Results on the sample agent

30 cases, offline fake model. These show that the harness works, not how good any real model is.

| Version | Contains pass rate | ToolCalled pass rate | Cost per experiment (1 trial) | Gate |
|---|---|---|---|---|
| baseline | 86.2% | 86.2% | $0.005941 | |
| better topic keywords | 100% | 100% | $0.006602 | passes |
| shorter answers, no order lookups | 3.4% | 65.5% | $0.005527 | fails |

- The improvement fixes 4 paraphrased questions and raises cost by 11%
- The bad change looks cheaper, which is why quality has to be checked next to cost
- Costs use a made-up price for the fake model

## How well AgentLens works

Measured on one Windows 11 laptop. Method and raw numbers: [docs/evaluation-report.md](docs/evaluation-report.md) and [docs/benchmarks.md](docs/benchmarks.md). What testing found and what changed: [docs/improvements.md](docs/improvements.md).

| Metric | Result | Target |
|---|---|---|
| Injected agent faults caught | 422 of 422 | at least 95% |
| False alarms on correct runs | 0 of 298 | at most 2% |
| False regressions on identical agents (A/A) | 0 of 20 | at most 5% |
| Big and small degradations detected | 20 of 20 each | at least 95% (big) |
| 95% interval contains the true difference | 93% to 94% | about 95% |
| Tracing overhead, 200 ms model, median | 0.9% to 1.2% | under 5% |
| Spans written per second | 5,200 or more | at least 500 |
| Dashboard with a 10,000 span run | 0.8 s to show, longest freeze 0.17 s | under 2 s and 1 s |
| Lighthouse accessibility, all 3 pages | 100 | at least 90 |
| Python test coverage | 96% | at least 80% |
| Fresh copy to first result | about 3 minutes | under 10 minutes |

## Real model check

5 cases run once on 2026-12-01 with `groq:openai/gpt-oss-20b` as both agent and judge. Details: [docs/live-smoke.md](docs/live-smoke.md).

| Check | Result |
|---|---|
| Agent runs finished | 5 of 5 |
| Model name and token counts recorded | 10 of 10 model calls |
| Judge scored the runs | 5 of 5, scores 0.50 to 1.00 |
| Judge ranks a good answer above a bad one | 5 against 1 on a 5 point scale |
| Judge gives the same score 5 times | yes |
| API key found in the database | no |

## How it fits together

```text
Your LangGraph agent --callbacks--> AgentLensHandler --> SQLite <-- FastAPI (read only) <-- React dashboard
                                                          ^
Dataset (JSONL) --> agentlens run --> evaluators ---------+--> agentlens compare --> exit code
```

| Path | Contents |
|---|---|
| `src/agentlens/` | handler, writer, evaluators, runner, comparison, CLI, API |
| `dashboard/` | React and TypeScript app |
| `examples/` | sample agent, dataset, CI workflow |
| `tests/` | pytest suite, no network or API key needed |
| `scripts/` | benchmarks and the evaluation report |
| `docs/` | usage, [design decisions](docs/decisions.md), measurements and screenshots |

## Development

```bash
ruff check . && ruff format --check . && mypy && pytest
```

```bash
npm --prefix dashboard run lint && npm --prefix dashboard run test
```

- `python scripts/evaluation_report.py` regenerates the evaluation report
- `npm --prefix dashboard run dev` serves the dashboard on port 5173 while `agentlens serve` runs

## Limitations

- The comparison, fault and benchmark results come from a scripted fake model. A real model has only been run on 5 cases
- The LLM judge is not calibrated against human labels, and judge scores are only comparable for the same model and rubric
- Injected faults and synthetic noise are easier to detect than real regressions
- With fewer than 10 common cases the confidence interval is not used
- If every evaluation of an evaluator errors in one experiment, `compare` warns but does not fail the gate
- A synchronous agent that hangs is reported as a timeout, but its thread keeps running until the process ends
- Prices for real models in `agentlens.pricing` should be checked before you rely on cost numbers
- Built for LangChain and LangGraph, one SQLite file, one machine

## License

MIT
