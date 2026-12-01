import type { Evaluation } from '../api/types';
import { formatScore } from '../lib/format';
import { Badge } from './Badge';
import { ValueView } from './ValueView';

export function verdictOf(evaluation: Evaluation): string {
  if (evaluation.status !== 'ok') return evaluation.status;
  return evaluation.passed ? 'pass' : 'fail';
}

export function Evaluations({ evaluations }: { evaluations: Evaluation[] }) {
  return (
    <section aria-labelledby="evaluations-heading">
      <h2 id="evaluations-heading">Evaluations</h2>
      {evaluations.length === 0 ? (
        <p className="state">No evaluators scored this run.</p>
      ) : (
        <ul className="evaluations">
          {evaluations.map((evaluation) => (
            <li key={evaluation.evaluator}>
              <div className="evaluation-head">
                <h3>{evaluation.evaluator}</h3>
                <Badge label={verdictOf(evaluation)} />
                {evaluation.score !== null && <span>score {formatScore(evaluation.score)}</span>}
                <span className="muted">version {evaluation.evaluator_version}</span>
              </div>
              {evaluation.reason && <p className="reason">{evaluation.reason}</p>}
              {evaluation.judge_model && (
                <p className="muted">
                  Judged by {evaluation.judge_model}
                  {evaluation.raw_score !== null ? `, raw score ${evaluation.raw_score}` : ''}
                </p>
              )}
              {evaluation.details !== null && evaluation.details !== undefined && (
                <details>
                  <summary>Details</summary>
                  <ValueView label={`${evaluation.evaluator} details`} value={evaluation.details} />
                </details>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
