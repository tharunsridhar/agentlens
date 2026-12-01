# What testing found and what changed

Each row was measured, fixed and measured again on 2026-12-01, on a Windows 11 laptop unless the row says otherwise.

| Problem found | Before | After | Fix |
|---|---|---|---|
| Eval runner slow | 450 runs in 14.4 s | 5.3 s | one database connection per experiment instead of one per run |
| Tracing overhead, 200 ms model, p95 | 13.3% | 2.0% to 3.1% | writer keeps its connection open, rows built as plain dicts |
| Writer throughput | 1,157 spans/s | 5,200 spans/s or more | same change |
| 10,000 span run, time to show | 6.3 s | 0.8 s | large traces start collapsed, at most 500 rows drawn |
| 10,000 span run, longest freeze | 5.2 s | 0.17 s | same change |
| Lighthouse performance, experiment page, mobile | 74 | 84 (desktop 100) | gzip and long cache for assets |
| Lighthouse performance, run page, mobile | 88 | 93 (desktop 100) | same change |
| Lighthouse best practices, run page | 96 | 100 | larger code font |
| API returned 422 for every database route | all database routes broken | fixed | session dependency moved to module level |
| Local server could be reached through other host names | any `Host` accepted | refused | trusted host list |
| Dashboard file route on Windows could resolve network paths | request path reached the file system | only plain file names do | strict file name pattern |
| Smoke test counted failed model calls as missing token counts | 2 of 7 on a rate limited run | only answered calls counted | filter on call status |
| Smoke test did not say why it failed | `0 of 5` | names the rate limit and which one | short error with advice |
| Provider account id copied into the smoke report | present in error text | removed | scrubbed before writing and printing |
| Linux: traces lost without any error when the database file was deleted while the writer had it open | 1 test failed on both Linux jobs | all 5 CI jobs pass | writer reopens when the file at the path changes |

Smaller fixes:

- Comparison table cut off evaluator names in CI logs, and listed one line per case and evaluator
- Cost and latency columns were off screen in the dashboard tables
- Chart labels were faint in both themes
- Trace rows overlapped on phone width screens
- Single traced runs showed "No results yet" in `report` and a misleading message in the dashboard

## Still open

- Mobile Lighthouse performance on the experiment page is 84, mostly script time on a throttled CPU
- A real model has been run on 5 cases only, and the judge is not calibrated against human labels
