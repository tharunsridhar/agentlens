import { Link, useParams, useSearchParams } from 'react-router-dom';

import { useRun } from '../api/queries';
import type { Evaluation, RunDetail } from '../api/types';
import { Badge } from '../components/Badge';
import { Evaluations, verdictOf } from '../components/Evaluations';
import { SpanInspector } from '../components/SpanInspector';
import { SpanTree } from '../components/SpanTree';
import { Empty, ErrorState, Loading } from '../components/States';
import { ValueView } from '../components/ValueView';
import { formatCost, formatCount, formatDate, formatDuration, formatScore } from '../lib/format';
import { defaultSpan, firstFailingSpan } from '../lib/spans';
import { useTitle } from '../lib/useTitle';

function isFailing(evaluation: Evaluation): boolean {
  return evaluation.status === 'error' || evaluation.passed === false;
}

/** Plain-language account of what went wrong, shown before any trace detail. */
function FailureSummary({ run, failing }: { run: RunDetail; failing: Evaluation[] }) {
  if (run.status === 'ok' && failing.length === 0) return null;
  const origin = firstFailingSpan(run.spans);
  return (
    <section className="failure" aria-labelledby="failure-heading">
      <h2 id="failure-heading">Why this run failed</h2>
      {run.status !== 'ok' && (
        <p>
          The agent run ended with status <strong>{run.status}</strong>
          {run.error ? `: ${run.error}` : '.'}
        </p>
      )}
      {origin && (
        <p>
          The error started in the {origin.kind} span <strong>{origin.name}</strong>.
        </p>
      )}
      {failing.length > 0 && (
        <ul>
          {failing.map((evaluation) => (
            <li key={evaluation.evaluator}>
              <strong>{evaluation.evaluator}</strong> <Badge label={verdictOf(evaluation)} />{' '}
              {evaluation.score !== null && <span>({formatScore(evaluation.score)}) </span>}
              <span>{evaluation.reason ?? 'No reason was recorded.'}</span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function RunView({ run }: { run: RunDetail }) {
  const [params, setParams] = useSearchParams();
  const failing = run.evaluations.filter(isFailing);
  const selected = defaultSpan(run.spans, params.get('span'), failing.length > 0);

  const select = (id: string) => {
    const next = new URLSearchParams(params);
    next.set('span', id);
    setParams(next, { replace: true });
  };

  return (
    <>
      <dl className="facts">
        <div>
          <dt>Status</dt>
          <dd>
            <Badge label={run.status} />
          </dd>
        </div>
        <div>
          <dt>Started</dt>
          <dd>
            <time dateTime={run.started_at}>{formatDate(run.started_at)}</time>
          </dd>
        </div>
        <div>
          <dt>Trial</dt>
          <dd>{run.trial_idx}</dd>
        </div>
        <div>
          <dt>Latency</dt>
          <dd>{formatDuration(run.latency_ms)}</dd>
        </div>
        <div>
          <dt>Tokens</dt>
          <dd>{formatCount(run.total_tokens)}</dd>
        </div>
        <div>
          <dt>Cost</dt>
          <dd>{formatCost(run.total_cost, run.cost_partial)}</dd>
        </div>
        {run.tags.length > 0 && (
          <div>
            <dt>Tags</dt>
            <dd>{run.tags.join(', ')}</dd>
          </div>
        )}
      </dl>

      <FailureSummary run={run} failing={failing} />

      <section aria-labelledby="io-heading">
        <h2 id="io-heading">Input and output</h2>
        <div className="io">
          <div>
            <h3>Input</h3>
            <ValueView label="Run input" value={run.input} />
          </div>
          <div>
            <h3>Output</h3>
            <ValueView label="Run output" value={run.output} />
          </div>
          <div>
            <h3>Expected</h3>
            <ValueView label="Expected values" value={run.expected} />
          </div>
        </div>
      </section>

      <section aria-labelledby="trace-heading">
        <h2 id="trace-heading">Trace</h2>
        {selected ? (
          <div className="trace">
            <SpanTree roots={run.spans} selectedId={selected.id} onSelect={select} />
            <SpanInspector key={selected.id} span={selected} />
          </div>
        ) : (
          <Empty>No spans were recorded for this run.</Empty>
        )}
      </section>

      <Evaluations evaluations={run.evaluations} />
    </>
  );
}

export function RunPage() {
  const { id = '' } = useParams();
  const query = useRun(id);
  const run = query.data;
  useTitle(run ? `${run.case_key} in ${run.experiment_name}` : 'Run');
  return (
    <>
      <nav className="crumbs" aria-label="Breadcrumb">
        <Link to="/">Experiments</Link>
        {run && (
          <>
            <span aria-hidden="true">/</span>
            <Link to={`/experiments/${encodeURIComponent(run.experiment_name)}`}>
              {run.experiment_name}
            </Link>
            <span aria-hidden="true">/</span>
            <span aria-current="page">{run.case_key}</span>
          </>
        )}
      </nav>
      <h1>{run ? run.case_key : 'Run'}</h1>
      {query.isPending && <Loading label="run" />}
      {query.isError && (
        <ErrorState
          title="Could not load this run"
          error={query.error}
          onRetry={() => void query.refetch()}
        />
      )}
      {run && <RunView key={run.id} run={run} />}
    </>
  );
}
