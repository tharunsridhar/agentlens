import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';

import { cases, evaluation, experiment, run, span } from './fixtures';
import { mockApi, renderApp } from './utils';

const treeItems = () => within(screen.getByRole('tree')).getAllByRole('treeitem');
const selected = () => screen.getByRole('treeitem', { selected: true });

describe('U-002 span tree and waterfall', () => {
  it('lists spans in start order with the nesting from the data', async () => {
    mockApi({ '/runs/run-bad': { body: run } });
    renderApp('/runs/run-bad');
    await screen.findByRole('tree');

    expect(
      treeItems().map((item) => [item.dataset.spanId, item.getAttribute('aria-level')]),
    ).toEqual([
      ['s-root', '1'],
      ['s-router', '2'],
      ['s-llm', '3'],
      ['s-retrieve', '2'],
      ['s-tool', '3'],
    ]);
  });

  it('places each duration bar on the shared timeline', async () => {
    mockApi({ '/runs/run-bad': { body: run } });
    renderApp('/runs/run-bad');
    await screen.findByRole('tree');

    const bar = (id: string) =>
      document.querySelector<HTMLElement>(`[data-span-id="${id}"] .bar`)?.style;
    expect(bar('s-root')?.left).toBe('0%');
    expect(bar('s-root')?.width).toBe('100%');
    expect(parseFloat(bar('s-tool')?.left ?? '')).toBeCloseTo(60, 1);
    expect(parseFloat(bar('s-tool')?.width ?? '')).toBeCloseTo(20, 1);
  });

  it('can be driven with the keyboard', async () => {
    mockApi({ '/runs/run-bad': { body: run } });
    const user = userEvent.setup();
    renderApp('/runs/run-bad?span=s-root');
    await screen.findByRole('tree');

    selected().focus();
    await user.keyboard('{ArrowDown}');
    expect(selected()).toHaveAttribute('data-span-id', 's-router');
    expect(selected()).toHaveFocus();

    await user.keyboard('{ArrowLeft}');
    expect(selected()).toHaveAttribute('aria-expanded', 'false');
    expect(treeItems()).toHaveLength(4);

    await user.keyboard('{ArrowRight}{ArrowRight}');
    expect(selected()).toHaveAttribute('data-span-id', 's-llm');

    await user.keyboard('{ArrowLeft}');
    expect(selected()).toHaveAttribute('data-span-id', 's-router');

    await user.keyboard('{End}');
    expect(selected()).toHaveAttribute('data-span-id', 's-tool');
    await user.keyboard('{ArrowUp}{Home}');
    expect(selected()).toHaveAttribute('data-span-id', 's-root');
  });

  it('moves the selection up when a parent of the selected span is closed', async () => {
    mockApi({ '/runs/run-bad': { body: run } });
    const user = userEvent.setup();
    renderApp('/runs/run-bad');
    await screen.findByRole('tree');

    const twisty = document.querySelector('[data-span-id="s-retrieve"] .twisty');
    await user.click(twisty as Element);

    expect(selected()).toHaveAttribute('data-span-id', 's-retrieve');
    expect(treeItems()).toHaveLength(4);
  });
});

describe('U-003 from a failed case to the failing span', () => {
  it('opens a failed case and highlights the span where the error began', async () => {
    mockApi({
      '/experiments': { body: [experiment] },
      '/experiments/baseline': { body: experiment },
      '/experiments/baseline/cases': { body: cases },
      '/runs/run-bad': { body: run },
    });
    const user = userEvent.setup();
    renderApp('/experiments/baseline');

    await user.click(await screen.findByRole('link', { name: 'order-07' }));

    await screen.findByRole('tree');
    expect(selected()).toHaveAttribute('data-span-id', 's-tool');
    expect(selected()).toHaveClass('tree-row-error');
    const inspector = screen.getByRole('region', { name: 'get_order_status' });
    expect(within(inspector).getByRole('region', { name: 'Span error' })).toHaveTextContent(
      'order service unavailable',
    );
    expect(within(inspector).getByRole('region', { name: 'Span input' })).toHaveTextContent(
      'A-100',
    );
    const why = screen.getByRole('region', { name: 'Why this run failed' });
    expect(why).toHaveTextContent('The error started in the tool span get_order_status.');
  });

  it('honours the span in the address and shows messages as text', async () => {
    mockApi({ '/runs/run-bad': { body: run } });
    renderApp('/runs/run-bad?span=s-llm');
    await screen.findByRole('tree');

    expect(selected()).toHaveAttribute('data-span-id', 's-llm');
    const inspector = screen.getByRole('region', { name: 'FakeChatModel' });
    expect(within(inspector).getByText('human')).toBeInTheDocument();
    expect(within(inspector).getByText('Where is order A-100?')).toBeInTheDocument();
    expect(inspector).toHaveTextContent('fake-model');
    expect(inspector).toHaveTextContent('$0.000052');
  });

  it('writes the chosen span to the address', async () => {
    mockApi({ '/runs/run-bad': { body: run } });
    const user = userEvent.setup();
    renderApp('/runs/run-bad');
    await screen.findByRole('tree');

    await user.click(screen.getByRole('treeitem', { name: /^router, node/ }));

    expect(screen.getByTestId('location')).toHaveTextContent('/runs/run-bad?span=s-router');
  });

  it('selects the last model call and states the reason when only a check failed', async () => {
    const quiet = {
      ...run,
      status: 'ok' as const,
      error: null,
      output: 'Please contact support.',
      spans: [
        span({
          id: 'root',
          name: 'LangGraph',
          children: [
            span({
              id: 'first',
              name: 'router-model',
              kind: 'llm',
              started_at: '2026-12-01T10:00:00.001000+00:00',
            }),
            span({
              id: 'last',
              name: 'answer-model',
              kind: 'llm',
              started_at: '2026-12-01T10:00:00.005000+00:00',
            }),
          ],
        }),
      ],
      evaluations: [
        evaluation({
          evaluator: 'Contains',
          score: 0,
          passed: false,
          reason: "missing keyword 'refund'",
        }),
        evaluation({
          evaluator: 'LLMJudge',
          judge_model: 'fake:judge',
          raw_score: 5,
          details: { note: 'fine' },
        }),
      ],
    };
    mockApi({ '/runs/run-bad': { body: quiet } });
    renderApp('/runs/run-bad');
    await screen.findByRole('tree');

    expect(selected()).toHaveAttribute('data-span-id', 'last');
    const why = screen.getByRole('region', { name: 'Why this run failed' });
    expect(why).toHaveTextContent("missing keyword 'refund'");
    expect(why).not.toHaveTextContent('LLMJudge');
    expect(screen.getByText('Judged by fake:judge, raw score 5')).toBeInTheDocument();
  });

  it('selects the root and shows no failure box for a passing run', async () => {
    const passing = {
      ...run,
      status: 'ok' as const,
      error: null,
      spans: [span({ id: 'root', name: 'LangGraph' })],
      evaluations: [evaluation({ evaluator: 'Contains' })],
    };
    mockApi({ '/runs/run-bad': { body: passing } });
    renderApp('/runs/run-bad');
    await screen.findByRole('tree');

    expect(selected()).toHaveAttribute('data-span-id', 'root');
    expect(screen.queryByRole('region', { name: 'Why this run failed' })).toBeNull();
  });
});
