import type { SpanNode } from '../api/types';
import { formatCost, formatCount, formatDuration } from '../lib/format';
import { Badge } from './Badge';
import { ValueView } from './ValueView';

export function SpanInspector({ span }: { span: SpanNode }) {
  const isModelCall = span.kind === 'llm';
  const hasAttributes = Object.keys(span.attributes).length > 0;
  return (
    <section className="inspector" aria-labelledby="inspector-heading">
      <h2 id="inspector-heading">{span.name}</h2>
      <dl className="facts">
        <div>
          <dt>Kind</dt>
          <dd>{span.kind}</dd>
        </div>
        <div>
          <dt>Status</dt>
          <dd>
            <Badge label={span.status} />
          </dd>
        </div>
        <div>
          <dt>Duration</dt>
          <dd>{formatDuration(span.duration_ms)}</dd>
        </div>
        {span.model && (
          <div>
            <dt>Model</dt>
            <dd>{span.model}</dd>
          </div>
        )}
        {isModelCall && (
          <>
            <div>
              <dt>Prompt tokens</dt>
              <dd>{formatCount(span.prompt_tokens)}</dd>
            </div>
            <div>
              <dt>Completion tokens</dt>
              <dd>{formatCount(span.completion_tokens)}</dd>
            </div>
            <div>
              <dt>Cost</dt>
              <dd>{formatCost(span.cost)}</dd>
            </div>
          </>
        )}
      </dl>
      {span.error && (
        <div className="state state-error">
          <h3>Error</h3>
          <pre className="code" tabIndex={0} role="region" aria-label="Span error">
            {span.error}
          </pre>
        </div>
      )}
      {span.attributes.truncated === true && (
        <p className="warnings">This payload was larger than 64 KB and was cut when stored.</p>
      )}
      <h3>Input</h3>
      <ValueView label="Span input" value={span.input} />
      <h3>Output</h3>
      <ValueView label="Span output" value={span.output} />
      {hasAttributes && (
        <details>
          <summary>Attributes</summary>
          <ValueView label="Span attributes" value={span.attributes} />
        </details>
      )}
    </section>
  );
}
