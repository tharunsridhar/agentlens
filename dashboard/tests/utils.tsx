import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render } from '@testing-library/react';
import { MemoryRouter, useLocation } from 'react-router-dom';
import { vi } from 'vitest';

import { App } from '../src/App';

export type Reply = { status?: number; body: unknown };

/** Replace fetch with a lookup by path and query. A path without query matches any query. */
export function mockApi(routes: Record<string, Reply>) {
  const fetchMock = vi.fn<(input: string, init?: RequestInit) => Promise<Response>>((input) => {
    const url = new URL(input);
    const reply = routes[`${url.pathname}${url.search}`] ?? routes[url.pathname];
    const status = reply?.status ?? (reply ? 200 : 404);
    const body = reply ? reply.body : { detail: `No mock for ${url.pathname}${url.search}` };
    return Promise.resolve(
      new Response(JSON.stringify(body), {
        status,
        headers: { 'Content-Type': 'application/json' },
      }),
    );
  });
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

function Location() {
  const location = useLocation();
  return <output data-testid="location">{`${location.pathname}${location.search}`}</output>;
}

export function renderApp(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <App />
        <Location />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}
