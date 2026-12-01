export type Tone = 'good' | 'bad' | 'warn' | 'quiet';

const TONES: Record<string, Tone> = {
  completed: 'good',
  ok: 'good',
  pass: 'good',
  improved: 'good',
  failed: 'bad',
  fail: 'bad',
  error: 'bad',
  timeout: 'bad',
  regressed: 'bad',
  running: 'warn',
  interrupted: 'warn',
};

/** A status word. The word carries the meaning, the colour only helps scanning. */
export function Badge({ label, tone }: { label: string; tone?: Tone }) {
  return <span className={`badge badge-${tone ?? TONES[label] ?? 'quiet'}`}>{label}</span>;
}
