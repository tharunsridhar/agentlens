# Evaluation report

How well AgentLens itself works. All numbers come from `python scripts/evaluation_report.py`.

## Setup

- Date: 2026-12-01
- Machine: Windows 11, one developer laptop
- Versions: python 3.11.9, agentlens 0.1.0, langchain 1.5.2, langchain-core 1.8.5, langgraph 1.2.24
- Model: the offline fake model. No result here says anything about a real LLM

## Scorecard

| Area | Metric | Target | Result | Pass |
| --- | --- | --- | --- | --- |
| Evaluators | Injected faults caught | at least 95% | 422/422 (100.0%) | yes |
| Evaluators | False alarms on clean runs | at most 2% | 0/298 | yes |
| Compare | A/A false positives | at most 5% | 0% | yes |
| Compare | Big degradation detected | at least 95% | 100% | yes |
| Judge | Agreement with human labels | kappa at least 0.6 | not measured | open |

Tracing overhead, throughput and storage are in the benchmark section below.

## Fault injection

Correct runs of the sample agent were corrupted on purpose: keywords removed, tool calls dropped, reordered or given wrong arguments, loops added, budgets exceeded and structured replies broken.

| Evaluator | Caught | Injected |
| --- | --- | --- |
| Contains | 57 | 57 |
| ExactMatch | 1 | 1 |
| JsonSchemaValid | 120 | 120 |
| MaxCost | 30 | 30 |
| MaxLatency | 30 | 30 |
| Regex | 30 | 30 |
| StepBudget | 30 | 30 |
| ToolArgsMatch | 31 | 31 |
| ToolCalled | 31 | 31 |
| TrajectoryMatch | 62 | 62 |

## Comparison reliability

A noisy agent loses each expected keyword with a known probability. 20 comparisons per variant, 30 cases, 3 trials each, tolerance 0.05.

| Variant | True delta | Mean measured delta | Gate failed | Marked improved |
| --- | --- | --- | --- | --- |
| A/A (no change) | +0.00 | +0.0033 | 0% | 5% |
| small degradation | -0.10 | -0.0992 | 100% | 0% |
| big degradation | -0.50 | -0.5019 | 100% | 0% |
| improvement | +0.10 | +0.1024 | 0% | 100% |

Share of 95% bootstrap intervals that contain the true difference:

- no difference: 94.1%
- difference of -0.10: 93.3%

- Cost-only change: quality delta +0.000, cost $0.000120 to $0.000012, gate passed
- Eval runtime: 90 runs of the sample agent with 9 evaluators in 1.35 s

## Tracing benchmark

```text
machine: Windows 11, Python 3.11.9

overhead_200ms_model
  runs: 60
  plain_median_ms: 208.924
  traced_median_ms: 211.741
  overhead_median_pct: 1.215
  overhead_p95_pct: 3.113
  extra_median_ms: 2.512
  extra_p95_ms: 6.500

overhead_zero_delay
  runs: 400
  plain_median_ms: 1.730
  traced_median_ms: 2.488
  overhead_median_pct: 44.310
  overhead_p95_pct: 97.211
  extra_median_ms: 0.747
  extra_p95_ms: 1.742
  spans_per_run: 6
  extra_per_span_ms: 0.124

writer_throughput
  spans: 20,000
  stored: 20,000
  seconds: 1.419
  spans_per_second: 14,091.174
  bytes_per_span: 957.850

load_accounting
  emitted: 100,000
  delivered: 10,100
  dropped: 89,900
  rows: 10,100
  unaccounted: 0
  emit_seconds: 0.070

targets met: yes
```

## Threats to validity

- Injected faults and synthetic noise are easier to detect than real regressions
- The noise model drops keywords independently; real model errors cluster by case
- Small datasets give wide intervals; with fewer than 10 cases the interval is not used
- The LLM judge has not been calibrated against human labels
- Judge scores depend on the judge model and rubric, so compare only like with like
- Timings come from one Windows laptop and vary between runs
- Nothing here shows that the results carry over to other agent frameworks
