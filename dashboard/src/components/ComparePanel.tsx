import { Link } from 'react-router-dom';

import { useCompare, useExperiments } from '../api/queries';
import type { CaseDelta, CompareReport } from '../api/types';
import { formatCost, formatDelta, formatDuration, formatScore } from '../lib/format';
import { Badge } from './Badge';
import { Empty, ErrorState, Loading } from './States';

function RunLink({ id, label, caseKey }: { id: string | null; label: string; caseKey: string }) {
  if (!id) return <span className="muted">no run</span>;
  return (
    <Link to={`/runs/${encodeURIComponent(id)}`} aria-label={`${label} run of ${caseKey}`}>
      {label}
    </Link>
  );
}

function CaseDeltas({ caption, rows }: { caption: string; rows: CaseDelta[] }) {
  return (
    <div className="scroll" tabIndex={0} role="region" aria-label={caption}>
      <table>
        <caption>{caption}</caption>
        <thead>
          <tr>
            <th scope="col">Case</th>
            <th scope="col">Evaluator</th>
            <th scope="col" className="num">
              Baseline
            </th>
            <th scope="col" className="num">
              Candidate
            </th>
            <th scope="col" className="num">
              Delta
            </th>
            <th scope="col">Traces</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={`${row.case_key}:${row.evaluator}`}>
              <th scope="row">{row.case_key}</th>
              <td>{row.evaluator}</td>
              <td className="num">{formatScore(row.baseline_score)}</td>
              <td className="num">{formatScore(row.candidate_score)}</td>
              <td className="num">{formatDelta(row.delta)}</td>
              <td className="links">
                <RunLink id={row.candidate_run_id} label="Candidate" caseKey={row.case_key} />
                <RunLink id={row.baseline_run_id} label="Baseline" caseKey={row.case_key} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function MissingCases({ title, keys }: { title: string; keys: string[] }) {
  if (keys.length === 0) return null;
  return (
    <p>
      <strong>
        {title} ({keys.length}):
      </strong>{' '}
      {keys.join(', ')}
    </p>
  );
}

function Report({ report }: { report: CompareReport }) {
  return (
    <>
      <div className={report.gate.failed ? 'verdict verdict-bad' : 'verdict'} role="status">
        <p>
          <strong>{report.gate.failed ? 'Gate failed' : 'Gate passed'}</strong>
          <span className="muted">
            {' '}
            {report.common_cases} common {report.common_cases === 1 ? 'case' : 'cases'}, tolerance{' '}
            {report.tolerance}
          </span>
        </p>
        {report.gate.reasons.length > 0 && (
          <ul>
            {report.gate.reasons.map((reason, index) => (
              <li key={index}>{reason}</li>
            ))}
          </ul>
        )}
      </div>
      {report.warnings.length > 0 && (
        <ul className="warnings" aria-label="Warnings">
          {report.warnings.map((warning, index) => (
            <li key={index}>{warning}</li>
          ))}
        </ul>
      )}
      <div className="scroll" tabIndex={0} role="region" aria-label="Score changes by evaluator">
        <table>
          <caption>Score changes by evaluator</caption>
          <thead>
            <tr>
              <th scope="col">Evaluator</th>
              <th scope="col" className="num">
                Cases
              </th>
              <th scope="col" className="num">
                Baseline
              </th>
              <th scope="col" className="num">
                Candidate
              </th>
              <th scope="col" className="num">
                Mean delta
              </th>
              <th scope="col" className="num">
                95% CI
              </th>
              <th scope="col">Verdict</th>
            </tr>
          </thead>
          <tbody>
            {report.evaluators.map((row) => (
              <tr key={row.name}>
                <th scope="row">
                  {row.name}
                  {!row.gated && <span className="muted"> (not gated)</span>}
                </th>
                <td className="num">{row.n}</td>
                <td className="num">{formatScore(row.baseline_mean)}</td>
                <td className="num">{formatScore(row.candidate_mean)}</td>
                <td className="num">{formatDelta(row.mean_delta)}</td>
                <td className="num">
                  {row.ci_low === null || row.ci_high === null
                    ? '–'
                    : `${formatDelta(row.ci_low)} to ${formatDelta(row.ci_high)}`}
                  {!row.ci_reliable && row.ci_low !== null && (
                    <span className="muted"> (low sample)</span>
                  )}
                </td>
                <td>
                  <Badge
                    label={
                      row.n === 0
                        ? 'no data'
                        : row.regressed
                          ? 'regressed'
                          : row.improved
                            ? 'improved'
                            : 'no change'
                    }
                  />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted">
        Cost {formatCost(report.cost.baseline)} to {formatCost(report.cost.candidate)}
        {report.cost_partial ? ' (partial)' : ''}. p95 latency{' '}
        {formatDuration(report.latency_p95_ms.baseline)} to{' '}
        {formatDuration(report.latency_p95_ms.candidate)}.
      </p>
      {report.regressed_cases.length > 0 ? (
        <CaseDeltas
          caption={`Regressed cases (${report.regressed_cases.length})`}
          rows={report.regressed_cases}
        />
      ) : (
        <Empty>No case got worse by more than the tolerance.</Empty>
      )}
      {report.improved_cases.length > 0 && (
        <details>
          <summary>Improved cases ({report.improved_cases.length})</summary>
          <CaseDeltas caption="Improved cases" rows={report.improved_cases} />
        </details>
      )}
      <MissingCases title="Missing in candidate" keys={report.missing_in_candidate} />
      <MissingCases title="Missing in baseline" keys={report.missing_in_baseline} />
    </>
  );
}

export function ComparePanel({
  candidate,
  baseline,
  onBaselineChange,
}: {
  candidate: string;
  baseline: string;
  onBaselineChange: (name: string) => void;
}) {
  const experiments = useExperiments();
  const comparison = useCompare(baseline, candidate);
  // Experiments without a summary (single traced runs) have nothing to compare.
  const options = (experiments.data ?? [])
    .filter((e) => e.summary !== null && e.name !== candidate)
    .map((e) => e.name);
  if (baseline !== '' && !options.includes(baseline)) options.unshift(baseline);

  return (
    <section aria-labelledby="compare-heading">
      <div className="section-head">
        <h2 id="compare-heading">Compare</h2>
        <label>
          Baseline
          <select
            value={baseline}
            onChange={(event) => onBaselineChange(event.target.value)}
            disabled={options.length === 0}
          >
            <option value="">Choose an experiment</option>
            {options.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </label>
      </div>
      {experiments.isPending && <Loading label="baseline choices" />}
      {experiments.isError && (
        <ErrorState
          title="Could not load baseline choices"
          error={experiments.error}
          onRetry={() => void experiments.refetch()}
        />
      )}
      {experiments.isSuccess && options.length === 0 && (
        <Empty>Run a second experiment to have something to compare against.</Empty>
      )}
      {baseline === '' && options.length > 0 && (
        <p className="muted">Pick a baseline to see what changed in this experiment.</p>
      )}
      {baseline !== '' && comparison.isPending && <Loading label="comparison" />}
      {baseline !== '' && comparison.isError && (
        <ErrorState
          title="Could not compare these experiments"
          error={comparison.error}
          onRetry={() => void comparison.refetch()}
        />
      )}
      {comparison.data && <Report report={comparison.data} />}
    </section>
  );
}
