import { keepPreviousData, useQuery } from '@tanstack/react-query';

import { getJson } from './client';
import type {
  CasePage,
  CompareReport,
  ExperimentDetail,
  ExperimentListItem,
  RunDetail,
} from './types';

export const PAGE_SIZE = 100;

export type CaseFilters = {
  failedOnly: boolean;
  tag: string;
  offset: number;
};

const encode = encodeURIComponent;

export function useExperiments() {
  return useQuery({
    queryKey: ['experiments'],
    queryFn: ({ signal }) => getJson<ExperimentListItem[]>('/experiments', signal),
  });
}

export function useExperiment(name: string) {
  return useQuery({
    queryKey: ['experiment', name],
    queryFn: ({ signal }) => getJson<ExperimentDetail>(`/experiments/${encode(name)}`, signal),
  });
}

export function useCases(name: string, filters: CaseFilters) {
  const params = new URLSearchParams();
  if (filters.failedOnly) params.set('failed', 'true');
  if (filters.tag) params.set('tag', filters.tag);
  params.set('limit', String(PAGE_SIZE));
  params.set('offset', String(filters.offset));
  const query = params.toString();
  return useQuery({
    queryKey: ['cases', name, query],
    queryFn: ({ signal }) =>
      getJson<CasePage>(`/experiments/${encode(name)}/cases?${query}`, signal),
    // Keeps the table in place while a filter change loads, but never across experiments.
    placeholderData: (previous, previousQuery) =>
      previousQuery?.queryKey[1] === name ? keepPreviousData(previous) : undefined,
  });
}

export function useCompare(baseline: string, candidate: string) {
  return useQuery({
    queryKey: ['compare', baseline, candidate],
    queryFn: ({ signal }) =>
      getJson<CompareReport>(
        `/compare?baseline=${encode(baseline)}&candidate=${encode(candidate)}`,
        signal,
      ),
    enabled: baseline !== '',
  });
}

export function useRun(id: string) {
  return useQuery({
    queryKey: ['run', id],
    queryFn: ({ signal }) => getJson<RunDetail>(`/runs/${encode(id)}`, signal),
  });
}
