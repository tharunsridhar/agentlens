import { QueryClient } from '@tanstack/react-query';

import { ApiError } from './api/client';

/** Retry network and server errors twice. A 404 or 400 will not fix itself. */
export function shouldRetry(failureCount: number, error: Error): boolean {
  if (error instanceof ApiError && error.status !== null && error.status < 500) return false;
  return failureCount < 2;
}

export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: { retry: shouldRetry, staleTime: 5_000, refetchOnWindowFocus: true },
    },
  });
}
