# Design decisions

Short notes on the choices that shape AgentLens and why they were made.

## Storage and data flow

- **SQLite only, through SQLAlchemy.** No server to run, and moving to Postgres later changes the engine, not the models
- **The SDK writes to the database directly and the API only reads.** No ingest endpoint, keys or accounts for a single user tool
- **One Python package under `src/`.** Splitting SDK and backend would mean two installs for no benefit here

## Tracing

- **LangChain callbacks, no monkey patching.** The span tree comes from `run_id` and `parent_run_id`. Callback events were printed from a real graph before the handler was written
- **Tracing never raises into the agent.** Every callback body is guarded and logs on failure
- **Two write paths.** The eval runner collects spans in memory and saves each run in one transaction, so no span is lost to a queue limit. Standalone handlers use a background writer with a bounded queue that drops the oldest first
- **Secrets are removed before truncation and storage**, so a cut payload cannot hide half a key
- **Unknown prices give no cost, never zero.** Totals are marked partial

## Scoring and comparison

- **Every score is between 0 and 1**, and a run passes when the score reaches the evaluator's threshold
- **Failed work is never scored 0 by a judge.** An unusable judge reply is retried once, then recorded as an error
- **The judge model has no default.** It is named in `AGENTLENS_JUDGE_MODEL`, and a missing value stops the run before any case
- **Pass rate counts only cases the evaluator applies to.** A failed run counts as not passing
- **Comparison is paired by case** with a 95% bootstrap interval from 2000 resamples and a fixed seed. An evaluator regresses when the mean drop is above the tolerance and the whole interval is below zero
- **A case whose runs all failed scores 0 in a comparison**, so a crashing version cannot pass the gate
- **With fewer than 10 common cases the interval is not used**, and a warning says so

## API and dashboard

- **The API and the dashboard share paths.** A request that accepts HTML gets the page, anything else gets JSON
- **Local only.** The server binds to 127.0.0.1, accepts only local host names and sends a content security policy
- **Model output is always rendered as text**
- **Large traces start collapsed** and draw at most 500 rows at a time

## Testing

- **No test calls a paid model or the network.** A scripted fake model stands in, and the real client path is rehearsed against a server on localhost
- **A real model check is separate and opt in** (`live.ps1`)
