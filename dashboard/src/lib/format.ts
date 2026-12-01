export const DASH = '–';

export function formatPercent(value: number | null | undefined): string {
  if (value === null || value === undefined) return DASH;
  const percent = value * 100;
  return `${Number.isInteger(percent) ? percent : percent.toFixed(1)}%`;
}

export function formatScore(value: number | null | undefined): string {
  return value === null || value === undefined ? DASH : value.toFixed(2);
}

export function formatDelta(value: number | null | undefined): string {
  if (value === null || value === undefined) return DASH;
  const text = value.toFixed(3);
  if (Number(text) === 0) return '0.000';
  return value > 0 ? `+${text}` : text;
}

export function formatDuration(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return DASH;
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  if (ms >= 10 || Number.isInteger(ms)) return `${Math.round(ms)} ms`;
  return `${ms.toFixed(2)} ms`;
}

/** Cost in dollars. Unknown cost is never shown as zero. */
export function formatCost(value: number | null | undefined, partial = false): string {
  if (value === null || value === undefined) return 'unknown';
  let text: string;
  if (value === 0) text = '$0';
  else if (value >= 1) text = `$${value.toFixed(2)}`;
  else if (value < 0.000001) text = '<$0.000001';
  else text = `$${value.toFixed(6).replace(/0+$/, '').replace(/\.$/, '')}`;
  return partial ? `${text} (partial)` : text;
}

export function formatCount(value: number | null | undefined): string {
  return value === null || value === undefined ? DASH : value.toLocaleString('en-US');
}

const dateFormat = new Intl.DateTimeFormat('en-GB', {
  day: 'numeric',
  month: 'short',
  year: 'numeric',
  hour: '2-digit',
  minute: '2-digit',
});

export function formatDate(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : dateFormat.format(date);
}
