import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { useState } from 'react';
import { describe, expect, it } from 'vitest';

import type { SpanNode } from '../src/api/types';
import { ROW_LIMIT, SpanTree } from '../src/components/SpanTree';
import { initiallyCollapsed } from '../src/lib/spans';

function span(id: string, children: SpanNode[] = []): SpanNode {
  return {
    id,
    parent_span_id: null,
    name: id,
    kind: 'chain',
    started_at: '2026-12-01T00:00:00.000000+00:00',
    ended_at: '2026-12-01T00:00:00.001000+00:00',
    duration_ms: 1,
    status: 'ok',
    input: null,
    output: null,
    error: null,
    model: null,
    prompt_tokens: null,
    completion_tokens: null,
    cost: null,
    attributes: {},
    children,
  };
}

function Harness({ roots, first }: { roots: SpanNode[]; first: string }) {
  const [selected, setSelected] = useState(first);
  return <SpanTree roots={roots} selectedId={selected} onSelect={setSelected} />;
}

const nested = [
  span(
    'root',
    Array.from({ length: 20 }, (_, i) =>
      span(
        `node-${i}`,
        Array.from({ length: 50 }, (_, j) => span(`leaf-${i}-${j}`)),
      ),
    ),
  ),
];

const flat = [
  span(
    'root',
    Array.from({ length: 700 }, (_, i) => span(`leaf-${i}`)),
  ),
];

describe('large traces (P-003)', () => {
  it('leaves small traces fully open', () => {
    expect(initiallyCollapsed([span('root', [span('a', [span('b')])])]).size).toBe(0);
  });

  it('opens only the path to the selected span', () => {
    const { container } = render(<Harness roots={nested} first="leaf-19-49" />);
    // root, 20 nodes and the 50 leaves of the one open node
    expect(container.querySelectorAll('[role="treeitem"]')).toHaveLength(71);
    expect(container.querySelector('[data-span-id="leaf-19-49"]')).not.toBeNull();
  });

  it('draws a limited window and reaches every row from the keyboard', async () => {
    const user = userEvent.setup();
    const { container } = render(<Harness roots={flat} first="root" />);
    const drawn = () => container.querySelectorAll('[role="treeitem"]').length;
    const row = (id: string) => container.querySelector<HTMLElement>(`[data-span-id="${id}"]`);
    expect(drawn()).toBe(ROW_LIMIT);
    row('root')?.focus();
    await user.keyboard('{End}');
    expect(row('leaf-699')).toHaveFocus();
    expect(screen.getByText(/earlier spans are not drawn/)).toBeInTheDocument();
    await user.keyboard('{Home}');
    expect(row('root')).toHaveFocus();
    await user.click(screen.getByText(/Show more spans/));
    expect(drawn()).toBe(701);
  });
});
