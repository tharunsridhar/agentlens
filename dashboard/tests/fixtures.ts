import type {
  CasePage,
  CompareReport,
  Evaluation,
  ExperimentDetail,
  ExperimentSummary,
  RunDetail,
  SpanNode,
} from '../src/api/types';

export const summary: ExperimentSummary = {
  total_cases: 30,
  total_runs: 30,
  ok_runs: 29,
  error_runs: 1,
  timeout_runs: 0,
  evaluators: {
    Contains: {
      threshold: 0.5,
      pass_rate: 0.9,
      mean_score: 0.88,
      cases_applicable: 30,
      cases_passed: 27,
      errors: 0,
      skipped: 0,
      pass_at_k: null,
      mean_flakiness: null,
    },
    ToolCalled: {
      threshold: 0.5,
      pass_rate: 0.8,
      mean_score: 0.8,
      cases_applicable: 25,
      cases_passed: 20,
      errors: 0,
      skipped: 5,
      pass_at_k: null,
      mean_flakiness: null,
    },
  },
  latency_p50_ms: 12,
  latency_p95_ms: 1450,
  total_tokens: 5230,
  total_cost: 0.00812,
  cost_partial: true,
  flakiness: {},
};

export const experiment: ExperimentDetail = {
  name: 'baseline',
  status: 'completed',
  dataset_name: 'dataset.jsonl',
  dataset_hash: 'abcdef0123456789abcdef0123456789',
  config: {},
  git_sha: null,
  versions: {},
  started_at: '2026-12-01T10:00:00.000000+00:00',
  finished_at: '2026-12-01T10:00:05.000000+00:00',
  summary,
};

export const candidate: ExperimentDetail = {
  ...experiment,
  name: 'prompt:v2',
  started_at: '2026-12-01T11:00:00.000000+00:00',
};

export const cases: CasePage = {
  total: 2,
  items: [
    {
      id: 'run-ok',
      case_key: 'pw-reset-01',
      trial_idx: 0,
      status: 'ok',
      latency_ms: 10,
      total_tokens: 120,
      total_cost: 0.0002,
      cost_partial: false,
      tags: ['account'],
      error: null,
      failed: false,
      scores: [{ evaluator: 'Contains', status: 'ok', score: 1, passed: true }],
    },
    {
      id: 'run-bad',
      case_key: 'order-07',
      trial_idx: 0,
      status: 'error',
      latency_ms: 22,
      total_tokens: null,
      total_cost: null,
      cost_partial: true,
      tags: ['order'],
      error: 'ValueError: order service unavailable',
      failed: true,
      scores: [{ evaluator: 'Contains', status: 'skipped', score: null, passed: null }],
    },
  ],
};

export function span(overrides: Partial<SpanNode> & Pick<SpanNode, 'id' | 'name'>): SpanNode {
  return {
    parent_span_id: null,
    kind: 'chain',
    started_at: '2026-12-01T10:00:00.000000+00:00',
    ended_at: '2026-12-01T10:00:00.010000+00:00',
    duration_ms: 10,
    status: 'ok',
    input: null,
    output: null,
    error: null,
    model: null,
    prompt_tokens: null,
    completion_tokens: null,
    cost: null,
    attributes: {},
    children: [],
    ...overrides,
  };
}

const at = (micros: number) => `2026-12-01T10:00:00.${String(micros).padStart(6, '0')}+00:00`;

/** Root, two nodes (listed out of order on purpose), an LLM call and a failing tool. */
export const failingTree: SpanNode[] = [
  span({
    id: 's-root',
    name: 'LangGraph',
    status: 'error',
    error: 'ValueError: order service unavailable',
    started_at: at(0),
    ended_at: at(10000),
    children: [
      span({
        id: 's-retrieve',
        name: 'retrieve',
        kind: 'node',
        status: 'error',
        error: 'ValueError: order service unavailable',
        started_at: at(5000),
        ended_at: at(9000),
        children: [
          span({
            id: 's-tool',
            name: 'get_order_status',
            kind: 'tool',
            status: 'error',
            error: 'ValueError: order service unavailable',
            input: { order_id: 'A-100' },
            started_at: at(6000),
            ended_at: at(8000),
            duration_ms: 2,
          }),
        ],
      }),
      span({
        id: 's-router',
        name: 'router',
        kind: 'node',
        started_at: at(1000),
        ended_at: at(4000),
        children: [
          span({
            id: 's-llm',
            name: 'FakeChatModel',
            kind: 'llm',
            model: 'fake-model',
            prompt_tokens: 40,
            completion_tokens: 6,
            cost: 0.000052,
            input: [[{ role: 'human', content: 'Where is order A-100?' }]],
            output: { role: 'ai', content: '{"intent": "order"}' },
            started_at: at(2000),
            ended_at: at(3000),
          }),
        ],
      }),
    ],
  }),
];

export function evaluation(
  overrides: Partial<Evaluation> & Pick<Evaluation, 'evaluator'>,
): Evaluation {
  return {
    evaluator_version: '1',
    status: 'ok',
    score: 1,
    passed: true,
    reason: null,
    details: null,
    judge_model: null,
    raw_score: null,
    created_at: '2026-12-01T10:00:01.000000+00:00',
    ...overrides,
  };
}

export const run: RunDetail = {
  id: 'run-bad',
  experiment_name: 'baseline',
  case_key: 'order-07',
  trial_idx: 0,
  status: 'error',
  input: { question: 'Where is order A-100?' },
  expected: { tools: ['get_order_status'] },
  output: null,
  error: 'ValueError: order service unavailable',
  started_at: '2026-12-01T10:00:00.000000+00:00',
  ended_at: '2026-12-01T10:00:00.010000+00:00',
  latency_ms: 10,
  total_tokens: 46,
  total_cost: 0.000052,
  cost_partial: false,
  tags: ['order'],
  spans: failingTree,
  evaluations: [
    evaluation({
      evaluator: 'ToolCalled',
      status: 'skipped',
      score: null,
      passed: null,
      reason: 'run failed',
    }),
  ],
};

export const report: CompareReport = {
  baseline: 'baseline',
  candidate: 'prompt:v2',
  tolerance: 0.05,
  common_cases: 29,
  missing_in_candidate: ['billing-03'],
  missing_in_baseline: [],
  warnings: ['The two experiments used different datasets.'],
  evaluators: [
    {
      name: 'Contains',
      gated: true,
      n: 29,
      baseline_mean: 0.9,
      candidate_mean: 0.6,
      mean_delta: -0.3,
      ci_low: -0.45,
      ci_high: -0.15,
      ci_reliable: true,
      regressed: true,
      improved: false,
    },
    {
      name: 'ToolCalled',
      gated: false,
      n: 25,
      baseline_mean: 0.8,
      candidate_mean: 0.8,
      mean_delta: 0,
      ci_low: 0,
      ci_high: 0,
      ci_reliable: true,
      regressed: false,
      improved: false,
    },
  ],
  regressed_cases: [
    {
      case_key: 'order-07',
      evaluator: 'Contains',
      baseline_score: 1,
      candidate_score: 0,
      delta: -1,
      baseline_run_id: 'base-run',
      candidate_run_id: 'run-bad',
    },
  ],
  improved_cases: [],
  cost: { baseline: 0.008, candidate: 0.006 },
  cost_partial: false,
  latency_p95_ms: { baseline: 20, candidate: 18 },
  gate: { failed: true, reasons: ['Contains regressed by 0.300'], exit_code: 1 },
};
