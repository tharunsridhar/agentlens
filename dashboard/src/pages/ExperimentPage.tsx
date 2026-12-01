import { lazy, Suspense } from 'react';
import { Link, useParams, useSearchParams } from 'react-router-dom';

import { type CaseFilters, useExperiment } from '../api/queries';
import type { ExperimentDetail, ExperimentSummary } from '../api/types';
import { Badge } from '../components/Badge';
import { CasesPanel } from '../components/CasesPanel';
import { ComparePanel } from '../components/ComparePanel';
import { Empty, ErrorState, Loading } from '../components/States';
import {
  formatCost,
  formatCount,
  formatDate,
  formatDuration,
  formatPercent,
  formatScore,
} from '../lib/format';
import { useTitle } from '../lib/useTitle';

const PassRateChart = lazy(() => import('../components/PassRateChart'));

function Card({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <div className="card">
      <dt>{label}</dt>
      <dd>
        <span className="card-value">{value}</span>
        {note && <span className="subline">{note}</span>}
      </dd>
    </div>
  );
}

function Aggregates({ summary }: { summary: ExperimentSummary }) {
  const evaluators = Object.entries(summary.evaluators);
  const trials = evaluators.some(([, e]) => e.pass_at_k !== null || e.mean_flakiness !== null);
  return (
    <section aria-labelledby="summary-heading">
      <h2 id="summary-heading">Summary</h2>
      <dl className="cards">
        <Card
          label="Cases"
          value={formatCount(summary.total_cases)}
          note={`${summary.total_runs} runs: ${summary.ok_runs} ok, ${summary.error_runs} error, ${summary.timeout_runs} timeout`}
        />
        <Card label="p50 latency" value={formatDuration(summary.latency_p50_ms)} />
        <Card label="p95 latency" value={formatDuration(summary.latency_p95_ms)} />
        <Card label="Tokens" value={formatCount(summary.total_tokens)} />
        <Card
          label="Cost"
          value={formatCost(summary.total_cost)}
          note={summary.cost_partial ? 'partial: some calls have no price' : undefined}
        />
      </dl>
      {evaluators.length === 0 ? (
        <Empty>No evaluator scores were recorded.</Empty>
      ) : (
        <div className="split">
          <div className="scroll" tabIndex={0} role="region" aria-label="Evaluator results">
            <table>
              <caption className="sr-only">Evaluator results</caption>
              <thead>
                <tr>
                  <th scope="col">Evaluator</th>
                  <th scope="col" className="num">
                    Pass rate
                  </th>
                  <th scope="col" className="num">
                    Mean
                  </th>
                  <th scope="col" className="num">
                    Passed
                  </th>
                  <th scope="col" className="num">
                    Errors
                  </th>
                  <th scope="col" className="num">
                    Skipped
                  </th>
                  {trials && (
                    <>
                      <th scope="col" className="num">
                        pass@k
                      </th>
                      <th scope="col" className="num">
                        Flakiness
                      </th>
                    </>
                  )}
                </tr>
              </thead>
              <tbody>
                {evaluators.map(([name, e]) => (
                  <tr key={name}>
                    <th scope="row">
                      {name}
                      <span className="subline">threshold {e.threshold}</span>
                    </th>
                    <td className="num">{formatPercent(e.pass_rate)}</td>
                    <td className="num">{formatScore(e.mean_score)}</td>
                    <td className="num">
                      {e.cases_passed}/{e.cases_applicable}
                    </td>
                    <td className="num">{e.errors}</td>
                    <td className="num">{e.skipped}</td>
                    {trials && (
                      <>
                        <td className="num">{formatPercent(e.pass_at_k)}</td>
                        <td className="num">{formatScore(e.mean_flakiness)}</td>
                      </>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Suspense fallback={<Loading label="chart" />}>
            <PassRateChart evaluators={summary.evaluators} />
          </Suspense>
        </div>
      )}
    </section>
  );
}

function Header({ experiment }: { experiment: ExperimentDetail }) {
  return (
    <dl className="facts">
      <div>
        <dt>Status</dt>
        <dd>
          <Badge label={experiment.status} />
        </dd>
      </div>
      <div>
        <dt>Started</dt>
        <dd>
          <time dateTime={experiment.started_at}>{formatDate(experiment.started_at)}</time>
        </dd>
      </div>
      <div>
        <dt>Dataset</dt>
        <dd>{experiment.dataset_name || '–'}</dd>
      </div>
      <div>
        <dt>Dataset hash</dt>
        <dd>
          <code title={experiment.dataset_hash}>{experiment.dataset_hash.slice(0, 12) || '–'}</code>
        </dd>
      </div>
      <div>
        <dt>Git commit</dt>
        <dd>
          <code>{experiment.git_sha?.slice(0, 10) ?? 'not recorded'}</code>
        </dd>
      </div>
    </dl>
  );
}

function isRunning(experiment: ExperimentDetail): boolean {
  return experiment.status === 'running';
}

export function ExperimentPage() {
  const { name = '' } = useParams();
  useTitle(name);
  const [params, setParams] = useSearchParams();
  const experiment = useExperiment(name);

  const filters: CaseFilters = {
    failedOnly: params.get('failed') === 'true',
    tag: params.get('tag') ?? '',
    offset: Math.max(0, Number.parseInt(params.get('offset') ?? '0', 10) || 0),
  };
  const baseline = params.get('baseline') ?? '';

  const update = (changes: Record<string, string>) => {
    const next = new URLSearchParams(params);
    for (const [key, value] of Object.entries(changes)) {
      if (value) next.set(key, value);
      else next.delete(key);
    }
    setParams(next, { replace: true });
  };

  return (
    <>
      <nav className="crumbs" aria-label="Breadcrumb">
        <Link to="/">Experiments</Link>
        <span aria-hidden="true">/</span>
        <span aria-current="page">{name}</span>
      </nav>
      <h1>{name}</h1>
      {experiment.isPending && <Loading label="experiment" />}
      {experiment.isError && (
        <ErrorState
          title="Could not load this experiment"
          error={experiment.error}
          onRetry={() => void experiment.refetch()}
        />
      )}
      {experiment.data && (
        // Keyed by name so that nothing carries over between experiments.
        <div key={name}>
          <Header experiment={experiment.data} />
          {experiment.data.summary ? (
            <Aggregates summary={experiment.data.summary} />
          ) : (
            <Empty>
              {isRunning(experiment.data)
                ? 'The summary appears when the run finishes.'
                : 'These are single traced runs, so there is no summary or comparison.'}
            </Empty>
          )}
          {(experiment.data.summary || isRunning(experiment.data)) && (
            <ComparePanel
              candidate={name}
              baseline={baseline}
              onBaselineChange={(value) => update({ baseline: value })}
            />
          )}
          <CasesPanel
            experiment={name}
            filters={filters}
            onChange={(next) =>
              update({
                failed: next.failedOnly ? 'true' : '',
                tag: next.tag,
                offset: next.offset > 0 ? String(next.offset) : '',
              })
            }
          />
        </div>
      )}
    </>
  );
}
