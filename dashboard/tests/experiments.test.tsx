import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';

import { candidate, cases, experiment } from './fixtures';
import { mockApi, renderApp } from './utils';

describe('U-001 experiment list', () => {
  it('shows rows with status, pass rates, cost and p95 latency, newest first', async () => {
    const fetchMock = mockApi({ '/experiments': { body: [experiment, candidate] } });
    renderApp('/');

    const table = await screen.findByRole('table');
    const rows = within(table).getAllByRole('row').slice(2);
    expect(rows).toHaveLength(2);
    expect(rows[0]).toHaveTextContent('prompt:v2');
    expect(rows[1]).toHaveTextContent('baseline');
    expect(rows[1]).toHaveTextContent('completed');
    expect(rows[1]).toHaveTextContent('90%');
    expect(rows[1]).toHaveTextContent('80%');
    expect(rows[1]).toHaveTextContent('$0.00812 (partial)');
    expect(rows[1]).toHaveTextContent('1.45 s');
    expect(within(table).getByRole('columnheader', { name: 'ToolCalled' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'prompt:v2' })).toHaveAttribute(
      'href',
      '/experiments/prompt%3Av2',
    );
    expect(document.title).toBe('Experiments · AgentLens');

    const [url, init] = fetchMock.mock.calls[0] ?? [];
    expect(url).toBe('http://localhost:8000/experiments');
    expect(init?.headers).toEqual({ Accept: 'application/json' });
  });

  it('opens the experiment page with its summary when a name is clicked', async () => {
    mockApi({
      '/experiments': { body: [experiment] },
      '/experiments/baseline': { body: experiment },
      '/experiments/baseline/cases': { body: cases },
    });
    const user = userEvent.setup();
    renderApp('/');

    await user.click(await screen.findByRole('link', { name: 'baseline' }));

    expect(await screen.findByRole('heading', { level: 2, name: 'Summary' })).toBeInTheDocument();
    expect(screen.getByText('partial: some calls have no price')).toBeInTheDocument();
    expect(
      await screen.findByRole('img', { name: /Pass rate by evaluator: Contains 90%/ }),
    ).toBeInTheDocument();
    expect(await screen.findByRole('link', { name: 'order-07' })).toHaveAttribute(
      'href',
      '/runs/run-bad',
    );
    expect(
      screen.getByText('Run a second experiment to have something to compare against.'),
    ).toBeInTheDocument();
  });
});

describe('case filters', () => {
  it('sends failed and tag filters to the API and keeps them in the address', async () => {
    const onlyFailed = { total: 1, items: [cases.items[1]] };
    const fetchMock = mockApi({
      '/experiments': { body: [experiment] },
      '/experiments/baseline': { body: experiment },
      '/experiments/baseline/cases': { body: cases },
      '/experiments/baseline/cases?failed=true&limit=100&offset=0': { body: onlyFailed },
      '/experiments/baseline/cases?failed=true&tag=order&limit=100&offset=0': {
        body: { total: 0, items: [] },
      },
    });
    const user = userEvent.setup();
    renderApp('/experiments/baseline');
    await screen.findByRole('link', { name: 'pw-reset-01' });

    await user.click(screen.getByRole('checkbox', { name: 'Failed only' }));
    await screen.findByRole('link', { name: 'order-07' });
    await expect.poll(() => screen.queryByRole('link', { name: 'pw-reset-01' })).toBeNull();

    await user.selectOptions(screen.getByRole('combobox', { name: 'Tag' }), 'order');
    expect(await screen.findByText('No runs match these filters.')).toBeInTheDocument();
    expect(screen.getByTestId('location')).toHaveTextContent(
      '/experiments/baseline?failed=true&tag=order',
    );
    expect(fetchMock.mock.calls.map(([url]) => url)).toContain(
      'http://localhost:8000/experiments/baseline/cases?failed=true&tag=order&limit=100&offset=0',
    );
  });

  it('pages through results when there are more than one page holds', async () => {
    const fetchMock = mockApi({
      '/experiments': { body: [experiment] },
      '/experiments/baseline': { body: experiment },
      '/experiments/baseline/cases': { body: { total: 250, items: cases.items } },
    });
    const user = userEvent.setup();
    renderApp('/experiments/baseline');

    expect(await screen.findByText('1 to 2 of 250')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Previous' })).toBeDisabled();
    await user.click(screen.getByRole('button', { name: 'Next' }));

    expect(await screen.findByText('101 to 102 of 250')).toBeInTheDocument();
    expect(fetchMock.mock.calls.map(([url]) => url)).toContain(
      'http://localhost:8000/experiments/baseline/cases?limit=100&offset=100',
    );
  });
});
