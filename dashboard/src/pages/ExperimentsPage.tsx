import { Link } from 'react-router-dom';

import { useExperiments } from '../api/queries';
import type { ExperimentListItem } from '../api/types';
import { Badge } from '../components/Badge';
import { Empty, ErrorState, Loading } from '../components/States';
import { DASH, formatCost, formatDate, formatDuration, formatPercent } from '../lib/format';
import { useTitle } from '../lib/useTitle';

function ExperimentsTable({ experiments }: { experiments: ExperimentListItem[] }) {
  const evaluators = [
    ...new Set(experiments.flatMap((e) => Object.keys(e.summary?.evaluators ?? {}))),
  ];
  const newestFirst = [...experiments].sort(
    (a, b) => Date.parse(b.started_at) - Date.parse(a.started_at),
  );
  return (
    <div className="scroll" tabIndex={0} role="region" aria-label="Experiments table">
      <table>
        <caption className="sr-only">Experiments, newest first</caption>
        <thead>
          <tr>
            <th scope="col" rowSpan={2}>
              Name
            </th>
            <th scope="col" rowSpan={2}>
              Status
            </th>
            <th scope="col" rowSpan={2}>
              Started
            </th>
            <th scope="col" rowSpan={2} className="num">
              Cases
            </th>
            <th scope="col" rowSpan={2} className="num">
              Cost
            </th>
            <th scope="col" rowSpan={2} className="num">
              p95 latency
            </th>
            {evaluators.length > 0 && (
              <th scope="colgroup" colSpan={evaluators.length} className="group">
                Pass rate
              </th>
            )}
          </tr>
          <tr>
            {evaluators.map((name) => (
              <th scope="col" key={name} className="num">
                {name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {newestFirst.map(({ name, status, started_at, dataset_name, summary }) => (
            <tr key={name}>
              <th scope="row">
                <Link className="nowrap" to={`/experiments/${encodeURIComponent(name)}`}>
                  {name}
                </Link>
                <span className="subline">{dataset_name}</span>
              </th>
              <td>
                <Badge label={status} />
              </td>
              <td className="nowrap">
                <time dateTime={started_at}>{formatDate(started_at)}</time>
              </td>
              <td className="num">{summary?.total_cases ?? DASH}</td>
              <td className="num">
                {summary ? formatCost(summary.total_cost, summary.cost_partial) : DASH}
              </td>
              <td className="num">{formatDuration(summary?.latency_p95_ms)}</td>
              {evaluators.map((evaluator) => (
                <td key={evaluator} className="num">
                  {formatPercent(summary?.evaluators[evaluator]?.pass_rate)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ExperimentsPage() {
  useTitle('Experiments');
  const query = useExperiments();
  return (
    <>
      <h1>Experiments</h1>
      {query.isPending && <Loading label="experiments" />}
      {query.isError && (
        <ErrorState
          title="Could not load experiments"
          error={query.error}
          onRetry={() => void query.refetch()}
        />
      )}
      {query.isSuccess &&
        (query.data.length === 0 ? (
          <Empty>
            <p>No experiments yet. Run one, then reload this page:</p>
            <pre className="code">
              agentlens run --agent examples/support_agent/graph.py:app --dataset
              examples/support_agent/dataset.jsonl --name baseline
            </pre>
          </Empty>
        ) : (
          <ExperimentsTable experiments={query.data} />
        ))}
    </>
  );
}
