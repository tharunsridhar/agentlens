import { Link } from 'react-router-dom';

import { type CaseFilters, PAGE_SIZE, useCases } from '../api/queries';
import type { CaseItem, CaseScore } from '../api/types';
import { formatCost, formatCount, formatDuration, formatScore } from '../lib/format';
import { Badge } from './Badge';
import { Empty, ErrorState, Loading } from './States';

const UNFILTERED: CaseFilters = { failedOnly: false, tag: '', offset: 0 };

function ScoreCell({ score }: { score: CaseScore | undefined }) {
  if (!score) return <span className="muted">–</span>;
  if (score.status === 'skipped') return <Badge label="skipped" />;
  if (score.status === 'error') return <Badge label="error" />;
  return (
    <span className="score nowrap">
      {formatScore(score.score)} <Badge label={score.passed ? 'pass' : 'fail'} />
    </span>
  );
}

function CasesTable({ items, evaluators }: { items: CaseItem[]; evaluators: string[] }) {
  const showTrial = items.some((item) => item.trial_idx > 0);
  return (
    <div className="scroll" tabIndex={0} role="region" aria-label="Case results">
      <table>
        <caption className="sr-only">Case results</caption>
        <thead>
          <tr>
            <th scope="col">Case</th>
            {showTrial && (
              <th scope="col" className="num">
                Trial
              </th>
            )}
            <th scope="col">Result</th>
            <th scope="col" className="num">
              Latency
            </th>
            <th scope="col" className="num">
              Tokens
            </th>
            <th scope="col" className="num">
              Cost
            </th>
            {evaluators.map((name) => (
              <th scope="col" key={name}>
                {name}
              </th>
            ))}
            <th scope="col">Tags</th>
          </tr>
        </thead>
        <tbody>
          {items.map((item) => (
            <tr key={item.id} className={item.failed ? 'row-failed' : undefined}>
              <th scope="row">
                <Link className="nowrap" to={`/runs/${encodeURIComponent(item.id)}`}>
                  {item.case_key}
                </Link>
                {item.error && <span className="row-error">{item.error}</span>}
              </th>
              {showTrial && <td className="num">{item.trial_idx}</td>}
              <td>
                {item.status === 'ok' ? (
                  <Badge label={item.failed ? 'failed' : 'pass'} />
                ) : (
                  <Badge label={item.status} />
                )}
              </td>
              <td className="num">{formatDuration(item.latency_ms)}</td>
              <td className="num">{formatCount(item.total_tokens)}</td>
              <td className="num">{formatCost(item.total_cost, item.cost_partial)}</td>
              {evaluators.map((name) => (
                <td key={name}>
                  <ScoreCell score={item.scores.find((s) => s.evaluator === name)} />
                </td>
              ))}
              <td>
                <span className="tags">
                  {item.tags.map((tag) => (
                    <span className="tag" key={tag}>
                      {tag}
                    </span>
                  ))}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function CasesPanel({
  experiment,
  filters,
  onChange,
}: {
  experiment: string;
  filters: CaseFilters;
  onChange: (filters: CaseFilters) => void;
}) {
  const cases = useCases(experiment, filters);
  // The unfiltered first page supplies the tag choices.
  const all = useCases(experiment, UNFILTERED);
  const items = cases.data?.items ?? [];
  const total = cases.data?.total ?? 0;
  const tags = [
    ...new Set([
      ...(all.data?.items ?? []).flatMap((item) => item.tags),
      ...items.flatMap((item) => item.tags),
      ...(filters.tag ? [filters.tag] : []),
    ]),
  ].sort();
  const evaluators = [...new Set(items.flatMap((item) => item.scores.map((s) => s.evaluator)))];
  const filtered = filters.failedOnly || filters.tag !== '';

  return (
    <section aria-labelledby="cases-heading">
      <div className="section-head">
        <h2 id="cases-heading">Cases</h2>
        <div className="filters">
          <label className="check">
            <input
              type="checkbox"
              checked={filters.failedOnly}
              onChange={(event) =>
                onChange({ ...filters, failedOnly: event.target.checked, offset: 0 })
              }
            />
            Failed only
          </label>
          <label>
            Tag
            <select
              value={filters.tag}
              onChange={(event) => onChange({ ...filters, tag: event.target.value, offset: 0 })}
            >
              <option value="">All tags</option>
              {tags.map((tag) => (
                <option key={tag} value={tag}>
                  {tag}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>
      {cases.isPending && <Loading label="cases" />}
      {cases.isError && (
        <ErrorState
          title="Could not load cases"
          error={cases.error}
          onRetry={() => void cases.refetch()}
        />
      )}
      {cases.isSuccess && items.length === 0 && (
        <Empty>
          {filtered ? 'No runs match these filters.' : 'This experiment has no runs yet.'}
        </Empty>
      )}
      {items.length > 0 && <CasesTable items={items} evaluators={evaluators} />}
      {cases.isSuccess && (total > items.length || filters.offset > 0) && (
        <nav className="pager" aria-label="Case pages">
          <button
            type="button"
            disabled={filters.offset === 0}
            onClick={() =>
              onChange({ ...filters, offset: Math.max(0, filters.offset - PAGE_SIZE) })
            }
          >
            Previous
          </button>
          <span>
            {items.length === 0
              ? `0 of ${total}`
              : `${filters.offset + 1} to ${filters.offset + items.length} of ${total}`}
          </span>
          <button
            type="button"
            disabled={filters.offset + items.length >= total}
            onClick={() => onChange({ ...filters, offset: filters.offset + PAGE_SIZE })}
          >
            Next
          </button>
        </nav>
      )}
    </section>
  );
}
