import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';

import { ApiError, getJson } from '../src/api/client';
import { shouldRetry } from '../src/queryClient';
import { cases, experiment, run } from './fixtures';
import { mockApi, renderApp } from './utils';

describe('U-005 loading, empty and error states', () => {
  it.each([
    ['/', 'Loading experiments…'],
    ['/experiments/baseline', 'Loading experiment…'],
    ['/runs/run-bad', 'Loading run…'],
  ])('shows a loading state on %s', (path, text) => {
    vi.stubGlobal('fetch', () => new Promise<Response>(() => {}));
    renderApp(path);
    expect(screen.getByText(text)).toBeInTheDocument();
  });

  it('explains how to create the first experiment', async () => {
    mockApi({ '/experiments': { body: [] } });
    renderApp('/');
    expect(await screen.findByText(/No experiments yet/)).toBeInTheDocument();
    expect(screen.getByText(/agentlens run --agent/)).toBeInTheDocument();
  });

  it('shows the API message and recovers on retry', async () => {
    mockApi({ '/experiments': { status: 500, body: { detail: 'The database is locked.' } } });
    const user = userEvent.setup();
    renderApp('/');
    expect(await screen.findByRole('alert')).toHaveTextContent('The database is locked.');

    mockApi({ '/experiments': { body: [experiment] } });
    await user.click(screen.getByRole('button', { name: 'Try again' }));
    expect(await screen.findByRole('link', { name: 'baseline' })).toBeInTheDocument();
  });

  it('says how to start the API when it cannot be reached', async () => {
    vi.stubGlobal('fetch', () => Promise.reject(new TypeError('Failed to fetch')));
    renderApp('/');
    expect(await screen.findByRole('alert')).toHaveTextContent('agentlens serve');
  });

  it('shows not found messages for unknown experiments, cases and runs', async () => {
    mockApi({
      '/experiments': { body: [] },
      '/experiments/nope': { status: 404, body: { detail: "No experiment named 'nope'." } },
    });
    renderApp('/experiments/nope');
    expect(await screen.findByRole('alert')).toHaveTextContent("No experiment named 'nope'.");
  });

  it('shows an error for an unknown run', async () => {
    mockApi({ '/runs/x': { status: 404, body: { detail: 'No run with id x.' } } });
    renderApp('/runs/x');
    expect(await screen.findByRole('alert')).toHaveTextContent('No run with id x.');
  });

  it('covers case errors and an experiment that has not finished', async () => {
    mockApi({
      '/experiments': { status: 500, body: {} },
      '/experiments/baseline': { body: { ...experiment, status: 'running', summary: null } },
      '/experiments/baseline/cases': { status: 500, body: { detail: 'cases broke' } },
    });
    renderApp('/experiments/baseline');
    expect(await screen.findByText('The summary appears when the run finishes.')).toBeVisible();
    expect(await screen.findByText('cases broke')).toBeInTheDocument();
    expect(await screen.findByText('The API request failed with status 500.')).toBeInTheDocument();
  });

  it('shows empty cases, spans and evaluations', async () => {
    mockApi({
      '/experiments': { body: [experiment] },
      '/experiments/baseline': { body: experiment },
      '/experiments/baseline/cases': { body: { total: 0, items: [] } },
      '/runs/run-bad': { body: { ...run, spans: [], evaluations: [] } },
    });
    const { unmount } = renderApp('/experiments/baseline');
    expect(await screen.findByText('This experiment has no runs yet.')).toBeInTheDocument();
    unmount();

    renderApp('/runs/run-bad');
    expect(await screen.findByText('No spans were recorded for this run.')).toBeInTheDocument();
    expect(screen.getByText('No evaluators scored this run.')).toBeInTheDocument();
  });

  it('has a page for unknown addresses', () => {
    mockApi({ '/experiments/baseline/cases': { body: cases } });
    renderApp('/nowhere');
    expect(screen.getByRole('heading', { name: 'Page not found' })).toBeInTheDocument();
  });
});

describe('API client', () => {
  it('reports invalid JSON', async () => {
    vi.stubGlobal('fetch', () => Promise.resolve(new Response('<html>', { status: 200 })));
    await expect(getJson('/experiments')).rejects.toThrow('not valid JSON');
  });

  it('uses a plain message when an error body is not JSON', async () => {
    vi.stubGlobal('fetch', () => Promise.resolve(new Response('boom', { status: 502 })));
    await expect(getJson('/experiments')).rejects.toThrow('status 502');
  });

  it('retries server and network failures but not client errors', () => {
    expect(shouldRetry(0, new ApiError('missing', 404))).toBe(false);
    expect(shouldRetry(0, new ApiError('broken', 500))).toBe(true);
    expect(shouldRetry(0, new ApiError('offline', null))).toBe(true);
    expect(shouldRetry(2, new ApiError('broken', 500))).toBe(false);
  });
});
