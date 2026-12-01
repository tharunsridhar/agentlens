import type { SpanNode } from '../api/types';

/** Milliseconds since the epoch, keeping the microseconds that Date.parse drops. */
export function timeMs(iso: string): number {
  const match = /^(.*T\d\d:\d\d:\d\d)(\.\d+)?(.*)$/.exec(iso);
  if (!match) return Date.parse(iso);
  const [, head = '', fraction, zone = ''] = match;
  return Date.parse(`${head}${zone}`) + (fraction ? Number(fraction) * 1000 : 0);
}

export type FlatSpan = {
  span: SpanNode;
  level: number;
  parentId: string | null;
  position: number;
  siblings: number;
};

function byStart(a: SpanNode, b: SpanNode): number {
  return timeMs(a.started_at) - timeMs(b.started_at);
}

/** Depth-first list of the tree, siblings in start order, skipping collapsed subtrees. */
export function flattenSpans(
  roots: SpanNode[],
  collapsed: ReadonlySet<string> = new Set(),
): FlatSpan[] {
  const out: FlatSpan[] = [];
  const walk = (nodes: SpanNode[], level: number, parentId: string | null) => {
    [...nodes].sort(byStart).forEach((span, index) => {
      out.push({ span, level, parentId, position: index + 1, siblings: nodes.length });
      if (!collapsed.has(span.id)) walk(span.children, level + 1, span.id);
    });
  };
  walk(roots, 1, null);
  return out;
}

/** Above this many spans the tree starts with deeper levels closed. */
export const LARGE_TRACE = 300;

/**
 * Which nodes start closed. A large trace opens only the root, so that the page stays
 * responsive; the selected span's ancestors are opened by the tree itself.
 */
export function initiallyCollapsed(roots: SpanNode[]): Set<string> {
  const closed = new Set<string>();
  const all = flattenSpans(roots);
  if (all.length <= LARGE_TRACE) return closed;
  for (const { span, level } of all) {
    if (level >= 2 && span.children.length > 0) closed.add(span.id);
  }
  return closed;
}

/** Ids of every ancestor of a span, nearest last. */
export function ancestorsOf(roots: SpanNode[], id: string): string[] {
  const search = (nodes: SpanNode[], trail: string[]): string[] | null => {
    for (const node of nodes) {
      if (node.id === id) return trail;
      const found = search(node.children, [...trail, node.id]);
      if (found) return found;
    }
    return null;
  };
  return search(roots, []) ?? [];
}

function hasFailedDescendant(span: SpanNode): boolean {
  return span.children.some((child) => child.status === 'error' || hasFailedDescendant(child));
}

/** The earliest failed span with no failed span below it, which is where a failure began. */
export function firstFailingSpan(roots: SpanNode[]): SpanNode | null {
  const origins = flattenSpans(roots)
    .map((item) => item.span)
    .filter((span) => span.status === 'error' && !hasFailedDescendant(span))
    .sort(byStart);
  return origins[0] ?? null;
}

/**
 * Which span to open first: a requested one, else where an error began, else (when a check
 * failed without any error) the last LLM call, else the root.
 */
export function defaultSpan(
  roots: SpanNode[],
  requested: string | null,
  evaluationFailed: boolean,
): SpanNode | null {
  const all = flattenSpans(roots).map((item) => item.span);
  const wanted = all.find((span) => span.id === requested);
  if (wanted) return wanted;
  const failing = firstFailingSpan(roots);
  if (failing) return failing;
  if (evaluationFailed) {
    const ordered = [...all].sort(byStart);
    const llm = ordered.filter((span) => span.kind === 'llm');
    return llm.at(-1) ?? ordered.at(-1) ?? null;
  }
  return all[0] ?? null;
}

export type Bar = { offset: number; width: number };

/** Position of each span on the shared timeline, as percentages. */
export function timeline(roots: SpanNode[]): Map<string, Bar> {
  const spans = flattenSpans(roots).map((item) => item.span);
  const ranges = spans.map((span) => {
    const start = timeMs(span.started_at);
    const end = span.ended_at ? timeMs(span.ended_at) : start + (span.duration_ms ?? 0);
    return { id: span.id, start, end: Math.max(start, end) };
  });
  const first = Math.min(...ranges.map((r) => r.start));
  const total = Math.max(...ranges.map((r) => r.end)) - first;
  return new Map(
    ranges.map((r) => {
      if (!(total > 0)) return [r.id, { offset: 0, width: 100 }];
      const offset = Math.min(99.5, ((r.start - first) / total) * 100);
      const width = Math.min(100 - offset, Math.max(0.5, ((r.end - r.start) / total) * 100));
      return [r.id, { offset, width }];
    }),
  );
}
