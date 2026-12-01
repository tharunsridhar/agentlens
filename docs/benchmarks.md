# Tracing benchmarks

Measured on 2026-12-01 with `python scripts/benchmark_overhead.py`.

- Machine: Windows 11, Python 3.11.9, SQLite file on local disk
- Agent: three LangGraph nodes, one tool call, one fake model call, 6 spans per run
- Model: `FakeChatModel`, so no network noise
- Other processes were running on the machine during the measurement, so expect some jitter

## Handler overhead

60 paired runs, model delay 200 ms, spans written to SQLite.

| Metric | Result | Target |
|---|---|---|
| Median run time without tracing | 205.4 ms | |
| Median run time with tracing | 207.1 ms | |
| Overhead, median | 0.89% | under 5% |
| Overhead, p95 | 1.98% | |
| Added time, median / p95 | 1.8 ms / 4.1 ms | |

400 paired runs, model delay 0 ms.

- Added time per run: 2.3 ms median, 6.8 ms p95
- Added time per span: about 0.39 ms
- Relative overhead here is 47%, because an agent that does no work finishes in about 5 ms
- Read the absolute number for this case, not the percentage

## Writer throughput and storage

| Metric | Result | Target |
|---|---|---|
| 20,000 spans written | all stored in 3.8 s | |
| Throughput | about 5,200 spans/s | at least 500/s |
| Storage | about 958 bytes per span | |

- Bytes per span depend on payload size, these spans carry a short help article
- Payloads are capped at 64 KB each

## Loss under load

100,000 spans emitted in 0.22 s into the default queue of 10,000.

| Emitted | Delivered | Dropped | Unaccounted |
|---|---|---|---|
| 100,000 | 10,100 | 89,900 | 0 |

- This is the drop policy working: the producer is far faster than the disk, so the oldest spans go first
- Every span is either stored or counted in `dropped_spans`
- A real agent emits a few spans per model call and does not reach this rate

## What was optimised

First measurement on the same machine, before tuning:

| Metric | Before | After |
|---|---|---|
| Overhead median, 200 ms model | 4.45% | 0.89% |
| Overhead p95, 200 ms model | 13.3% | 1.98% |
| Writer throughput | 1,157 spans/s | 5,200 spans/s |

- The writer now keeps its SQLite connection open while busy, so the log is not checkpointed after every batch
- Rows are built as plain dicts instead of ORM objects
- Secret patterns only run when their marker text is present
- Payload size is checked without serialising everything twice
