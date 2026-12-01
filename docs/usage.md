# Usage

## Trace any LangGraph or LangChain run

```python
from agentlens import AgentLensHandler

handler = AgentLensHandler(project="support-agent", run_name="v2-prompt")
result = app.invoke({"question": "How do I reset my password?"}, config={"callbacks": [handler]})
handler.flush()
```

- Each invocation shows up in the dashboard under the experiment `adhoc:support-agent`
- The handler never raises into your agent; failures are logged
- Spans are written by a background thread, so call `flush()` before you read them

## Redaction

- API keys that look like `sk-...`, `Bearer ...`, `AKIA...` or `ghp_...` are removed before anything is stored
- Add your own rule, for example for email addresses:

```python
import re


def hide_email(text: str) -> str:
    return re.sub(r"[\w.+-]+@[\w-]+\.\w+", "[email]", text)


handler = AgentLensHandler(project="support-agent", redact=hide_email)
```

## Cost

- Prices live in `agentlens.pricing`
- A model without a price gets `cost = null`, never 0, and totals are marked partial
- Add or correct a price:

```python
from agentlens.pricing import register_price

register_price("my-model", input_per_1k=0.0002, output_per_1k=0.0008)
```

## Datasets

One JSON object per line:

```json
{"id": "pw-reset-01", "input": {"question": "How do I reset my password?"}, "expected": {"contains": ["reset link"], "tools": ["search_kb"]}, "tags": ["account"]}
```

| `expected` key | Read by |
|---|---|
| `output` | `ExactMatch` |
| `contains` (list) | `Contains` |
| `tools` (list) | `ToolCalled` |
| `tool_calls` (list of `{name, args}`) | `ToolArgsMatch` |
| `trajectory` (list of tool names) | `TrajectoryMatch` |
| `schema` (object) | `JsonSchemaValid` |

```bash
agentlens datasets validate dataset.jsonl
```

## What the agent must look like

- Any object with `invoke` or `ainvoke`, normally a compiled LangGraph app
- It receives the case `input` unchanged
- Output: if it returns a dict, the value under `--output-key` (default `output`) is scored; without that key the content of the last item in `messages` is used; otherwise the whole result

## Evaluators

Create a Python file that defines `EVALUATORS`:

```python
from agentlens.evaluators import Contains, EvalContext, MaxLatency, ToolCalled, evaluator


@evaluator(name="Polite")
def polite(ctx: EvalContext) -> bool:
    return "please" in ctx.output_text.lower()


EVALUATORS = [Contains(threshold=1.0), ToolCalled(), MaxLatency(seconds=8), polite]
```

| Evaluator | Score |
|---|---|
| `ExactMatch` | 1 if the text equals `expected.output` |
| `Contains` | share of expected keywords found, ignoring case |
| `Regex(pattern)` | 1 if the pattern matches |
| `JsonSchemaValid(schema)` | 1 if the output parses and validates |
| `ToolCalled` | share of expected tools that were called |
| `ToolArgsMatch` | share of expected calls with matching arguments |
| `TrajectoryMatch(mode)` | `subsequence` (default), `strict` or `set` |
| `StepBudget(max_steps)` | 1 if the number of model calls is within the limit |
| `MaxLatency(seconds)` | 1 if the run was fast enough |
| `MaxCost(usd)` | 1 if cheap enough; skipped when the cost is unknown |
| `LLMJudge(rubric, scale)` | rubric score from 1 to `scale`, mapped to 0 to 1 |

- A run passes an evaluator when `score >= threshold` (default 0.5)
- An evaluator is skipped when the case lacks the field it needs
- If the agent fails or times out, evaluators are skipped with the reason `run failed` and the case counts as not passing

## LLM judge

```bash
pip install -e ".[openai]"
```

```powershell
$env:AGENTLENS_JUDGE_MODEL = "openai:<model-name>"
```

- No model is built in; you must name one
- The judge runs at temperature 0, retries once on a bad reply, then reports `error`
- Judge scores are only comparable for the same model and rubric

## Comparing

```bash
agentlens compare --baseline base --candidate new --tolerance 0.05 --gate Contains,ToolCalled
```

- A case regresses when its score drops by at least the tolerance
- An evaluator regresses when the mean drop is larger than the tolerance and the upper end of the 95% bootstrap interval is below 0
- With fewer than 10 common cases the interval is not used and a warning is printed
- A case whose runs all failed on one side counts as score 0 there
- `--fail-on-case-regression N` also fails the gate when N or more cases regress
- `--json` prints the full report

| Exit code | Meaning |
|---|---|
| 0 | success |
| 1 | regression detected |
| 2 | usage or configuration error |
| 3 | runtime error |

## Using a real model with the sample agent

```powershell
$env:AGENTLENS_AGENT_MODEL = "openai:<model-name>"
```

For a ready made check with a real agent and judge, run `live.ps1`, or `python scripts/live_smoke.py --model provider:model`.

| Exit code of the smoke test | Meaning |
|---|---|
| 0 | every check passed |
| 1 | a check failed, see `docs/live-smoke.md` |
| 2 | bad model value, missing package or key, or the model could not be called |

## Known limits

- A synchronous agent that never returns is reported as timed out, but its thread keeps running until the process ends
- The API loads all cases of an experiment before filtering, which is fine for thousands of cases and slow far beyond that
- One SQLite file and one machine; there is no server for remote ingestion
- Built for LangChain and LangGraph; other frameworks need an adapter
