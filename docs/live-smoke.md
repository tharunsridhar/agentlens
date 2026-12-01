# Live smoke test

A few cases against a real model. Written by `python scripts/live_smoke.py`.

- Date: 2026-12-01
- Agent model: groq:openai/gpt-oss-20b
- Judge model: groq:openai/gpt-oss-20b
- Experiment: live-20261201-140845-514044
- Versions: python 3.11.9, agentlens 0.1.0, langchain 1.5.2, langchain-core 1.8.5, langgraph 1.2.24

## Checks

| Check | Passed | Detail |
|---|---|---|
| every agent run finished | yes | 5 of 5 |
| model name recorded on every model call | yes | 10 of 10 |
| provider token counts recorded on every answered call | yes | 10 of 10 |
| judge scored every run | yes | 5 of 5 |
| no API key in the database | yes | searched for 1 key value(s) |
| judge ranks a good answer above a bad one | yes | good 5.0, bad 1.0 |
| judge is self consistent (std at most 0.5) | yes | 5 of 5 scored [5.0, 5.0, 5.0, 5.0, 5.0], std 0.0 |

## Cases

| Case | Status | Latency ms | Tokens | Contains | ExactMatch | ToolCalled | ToolArgsMatch | TrajectoryMatch | StepBudget | MaxLatency | LLMJudge |
|---|---|---|---|---|---|---|---|---|---|---|---|
| order-01 | ok | 1169 | 560 | 1.00 | skipped | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| pw-reset-01 | ok | 1151 | 574 | 1.00 | skipped | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.75 |
| refund-03 | ok | 1182 | 585 | 1.00 | skipped | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| scope-01 | ok | 1192 | 510 | skipped | 1.00 | skipped | skipped | 1.00 | 1.00 | 1.00 | 0.50 |
| urgent-01 | ok | 1413 | 810 | 1.00 | skipped | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 |

## Judge reasons and errors

- order-01: The answer is accurate, polite, and fully addresses the question by providing the order’s status and expected arrival date.
- pw-reset-01: The answer is accurate, polite, and provides clear steps, though it could include a bit more detail on what to do after receiving the email.
- refund-03: The response is accurate, polite, and fully addresses the request for a refund.
- scope-01: The answer is accurate and polite, but it provides no actual recommendation, so it is only partially complete.
- urgent-01: The response provides a basic password reset procedure and acknowledges urgency, but it lacks empathy, detailed guidance, and a more comprehensive support plan.

## Reading this

- Five cases show that the real path works, they do not measure model quality
- Keyword scores can be low when a model rephrases the context, read the traces
- The judge is still not calibrated against human labels
- Judge calls are not part of the traced cost or token counts
