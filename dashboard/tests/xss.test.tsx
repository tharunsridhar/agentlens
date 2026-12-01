import { screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import { cases, evaluation, experiment, report, run, span } from './fixtures';
import { mockApi, renderApp } from './utils';

const SCRIPT = '<script>window.__pwned = 1</script>';
const IMAGE = '<img src="x" onerror="window.__pwned = 2">';

function expectNothingInjected() {
  expect(document.querySelector('main script')).toBeNull();
  expect(document.querySelector('main img')).toBeNull();
  expect(document.querySelector('[onerror]')).toBeNull();
  expect('__pwned' in window).toBe(false);
}

describe('U-004 untrusted text is rendered as text', () => {
  it('keeps markup in run output, case key, reasons and span payloads inert', async () => {
    const alert = vi.fn();
    vi.stubGlobal('alert', alert);
    const hostile = {
      ...run,
      case_key: IMAGE,
      experiment_name: SCRIPT,
      output: SCRIPT,
      input: { question: IMAGE },
      error: IMAGE,
      tags: [SCRIPT],
      spans: [
        span({
          id: 'root',
          name: IMAGE,
          kind: 'llm',
          status: 'error',
          error: SCRIPT,
          model: IMAGE,
          input: [{ role: SCRIPT, content: IMAGE }],
          output: SCRIPT,
          attributes: { note: IMAGE },
        }),
      ],
      evaluations: [
        evaluation({
          evaluator: SCRIPT,
          passed: false,
          score: 0,
          reason: IMAGE,
          details: { diff: SCRIPT },
          judge_model: IMAGE,
        }),
      ],
    };
    mockApi({ '/runs/run-bad': { body: hostile } });
    renderApp('/runs/run-bad');
    await screen.findByRole('tree');

    expect(screen.getByRole('region', { name: 'Run output' }).textContent).toBe(SCRIPT);
    expect(screen.getByRole('heading', { level: 1 }).textContent).toBe(IMAGE);
    expect(screen.getByRole('region', { name: 'Why this run failed' }).textContent).toContain(
      IMAGE,
    );
    expectNothingInjected();
    expect(alert).not.toHaveBeenCalled();
  });

  it('keeps markup in case lists and comparison text inert', async () => {
    const hostileCases = {
      total: 1,
      items: [{ ...cases.items[1], case_key: IMAGE, error: SCRIPT, tags: [IMAGE] }],
    };
    mockApi({
      '/experiments': { body: [experiment, { ...experiment, name: 'other' }] },
      '/experiments/baseline': { body: { ...experiment, dataset_name: SCRIPT } },
      '/experiments/baseline/cases': { body: hostileCases },
      '/compare': {
        body: {
          ...report,
          warnings: [IMAGE],
          missing_in_candidate: [SCRIPT],
          gate: { failed: true, reasons: [SCRIPT], exit_code: 1 },
          regressed_cases: [{ ...report.regressed_cases[0], case_key: IMAGE }],
        },
      },
    });
    renderApp('/experiments/baseline?baseline=other');

    expect(await screen.findByRole('link', { name: IMAGE })).toBeInTheDocument();
    await screen.findByText('Gate failed');
    expect(screen.getByRole('list', { name: 'Warnings' }).textContent).toBe(IMAGE);
    expectNothingInjected();
  });
});
