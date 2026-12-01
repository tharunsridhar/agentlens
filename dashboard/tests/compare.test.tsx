import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';

import { candidate, cases, experiment, report } from './fixtures';
import { mockApi, renderApp } from './utils';

const routes = {
  '/experiments': { body: [experiment, candidate] },
  '/experiments/prompt%3Av2': { body: candidate },
  '/experiments/prompt%3Av2/cases': { body: cases },
  '/compare?baseline=baseline&candidate=prompt%3Av2': { body: report },
};

describe('U-006 compare', () => {
  it('shows the gate, deltas and regressed cases with links to both traces', async () => {
    const fetchMock = mockApi(routes);
    const user = userEvent.setup();
    renderApp('/experiments/prompt%3Av2');

    const select = await screen.findByRole('combobox', { name: 'Baseline' });
    await within(select).findByRole('option', { name: 'baseline' });
    expect(within(select).queryByRole('option', { name: 'prompt:v2' })).toBeNull();
    await user.selectOptions(select, 'baseline');

    expect(await screen.findByText('Gate failed')).toBeInTheDocument();
    expect(screen.getByText('Contains regressed by 0.300')).toBeInTheDocument();
    expect(screen.getByText('The two experiments used different datasets.')).toBeInTheDocument();

    const deltas = screen.getByRole('table', { name: 'Score changes by evaluator' });
    const contains = within(deltas).getByRole('row', { name: /^Contains/ });
    expect(contains).toHaveTextContent('0.90');
    expect(contains).toHaveTextContent('0.60');
    expect(contains).toHaveTextContent('-0.300');
    expect(contains).toHaveTextContent('-0.450 to -0.150');
    expect(contains).toHaveTextContent('regressed');
    const tools = within(deltas).getByRole('row', { name: /^ToolCalled/ });
    expect(tools).toHaveTextContent('not gated');
    expect(tools).toHaveTextContent('no change');

    expect(screen.getByRole('link', { name: 'Candidate run of order-07' })).toHaveAttribute(
      'href',
      '/runs/run-bad',
    );
    expect(screen.getByRole('link', { name: 'Baseline run of order-07' })).toHaveAttribute(
      'href',
      '/runs/base-run',
    );
    expect(screen.getByText(/billing-03/)).toBeInTheDocument();
    expect(screen.getByTestId('location')).toHaveTextContent('?baseline=baseline');
    expect(fetchMock.mock.calls.map(([url]) => url)).toContain(
      'http://localhost:8000/compare?baseline=baseline&candidate=prompt%3Av2',
    );
  });

  it('reports a passing gate with improvements and missing run links', async () => {
    mockApi({
      ...routes,
      '/compare?baseline=baseline&candidate=prompt%3Av2': {
        body: {
          ...report,
          warnings: [],
          regressed_cases: [],
          improved_cases: [{ ...report.regressed_cases[0], delta: 1, baseline_run_id: null }],
          missing_in_candidate: [],
          gate: { failed: false, reasons: [], exit_code: 0 },
        },
      },
    });
    renderApp('/experiments/prompt%3Av2?baseline=baseline');

    expect(await screen.findByText('Gate passed')).toBeInTheDocument();
    expect(screen.getByText('No case got worse by more than the tolerance.')).toBeInTheDocument();
    expect(screen.getByText('Improved cases (1)')).toBeInTheDocument();
    expect(screen.getByText('no run')).toBeInTheDocument();
  });

  it('shows the API error when the comparison fails', async () => {
    mockApi({
      ...routes,
      '/compare?baseline=baseline&candidate=prompt%3Av2': {
        status: 400,
        body: { detail: 'No cases are common to both experiments.' },
      },
    });
    renderApp('/experiments/prompt%3Av2?baseline=baseline');

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'No cases are common to both experiments.',
    );
  });
});
