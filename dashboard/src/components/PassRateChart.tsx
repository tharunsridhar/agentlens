import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';

import type { EvaluatorSummary } from '../api/types';
import { formatPercent } from '../lib/format';

// Recharts sets the tick colour as an inline style, so it cannot be overridden in CSS.
const TICK = { fill: 'var(--muted)', style: { fill: 'var(--muted)' } };

export default function PassRateChart({
  evaluators,
}: {
  evaluators: Record<string, EvaluatorSummary>;
}) {
  // An evaluator that scored nothing has no bar: unknown is not the same as zero.
  const data = Object.entries(evaluators).flatMap(([name, summary]) =>
    summary.pass_rate === null ? [] : [{ name, passRate: summary.pass_rate * 100 }],
  );
  const description = Object.entries(evaluators)
    .map(([name, summary]) => `${name} ${formatPercent(summary.pass_rate)}`)
    .join(', ');
  return (
    <div className="chart" role="img" aria-label={`Pass rate by evaluator: ${description}`}>
      <ResponsiveContainer width="100%" height={Math.max(120, data.length * 32 + 40)}>
        <BarChart
          data={data}
          layout="vertical"
          margin={{ top: 0, right: 16, bottom: 0, left: 0 }}
          accessibilityLayer={false}
        >
          <XAxis
            type="number"
            domain={[0, 100]}
            unit="%"
            ticks={[0, 25, 50, 75, 100]}
            tick={TICK}
          />
          <YAxis type="category" dataKey="name" width={130} tick={TICK} />
          <Tooltip
            cursor={false}
            formatter={(value) => [`${Number(value).toFixed(1)}%`, 'Pass rate']}
          />
          <Bar dataKey="passRate" barSize={14} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
