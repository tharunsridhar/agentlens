/** Response shapes of the read-only API. Mirrors src/agentlens/results.py and the API schemas. */

export type ExperimentStatus = 'running' | 'completed' | 'failed' | 'interrupted';
export type RunStatus = 'ok' | 'error' | 'timeout';
export type EvalStatus = 'ok' | 'error' | 'skipped';
export type SpanKind = 'chain' | 'node' | 'llm' | 'tool' | 'retriever';
export type SpanStatus = 'ok' | 'error';

export type EvaluatorSummary = {
  threshold: number;
  pass_rate: number | null;
  mean_score: number | null;
  cases_applicable: number;
  cases_passed: number;
  errors: number;
  skipped: number;
  pass_at_k: number | null;
  mean_flakiness: number | null;
};

export type ExperimentSummary = {
  total_cases: number;
  total_runs: number;
  ok_runs: number;
  error_runs: number;
  timeout_runs: number;
  evaluators: Record<string, EvaluatorSummary>;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
  total_tokens: number | null;
  total_cost: number | null;
  cost_partial: boolean;
  flakiness: Record<string, Record<string, number>>;
};

export type ExperimentListItem = {
  name: string;
  status: ExperimentStatus;
  dataset_name: string;
  started_at: string;
  finished_at: string | null;
  summary: ExperimentSummary | null;
};

export type ExperimentDetail = ExperimentListItem & {
  dataset_hash: string;
  config: Record<string, unknown>;
  git_sha: string | null;
  versions: Record<string, unknown>;
};

export type CaseScore = {
  evaluator: string;
  status: EvalStatus;
  score: number | null;
  passed: boolean | null;
};

export type CaseItem = {
  id: string;
  case_key: string;
  trial_idx: number;
  status: RunStatus;
  latency_ms: number;
  total_tokens: number | null;
  total_cost: number | null;
  cost_partial: boolean;
  tags: string[];
  error: string | null;
  failed: boolean;
  scores: CaseScore[];
};

export type CasePage = {
  total: number;
  items: CaseItem[];
};

export type SpanNode = {
  id: string;
  parent_span_id: string | null;
  name: string;
  kind: SpanKind;
  started_at: string;
  ended_at: string | null;
  duration_ms: number | null;
  status: SpanStatus;
  input: unknown;
  output: unknown;
  error: string | null;
  model: string | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  cost: number | null;
  attributes: Record<string, unknown>;
  children: SpanNode[];
};

export type Evaluation = {
  evaluator: string;
  evaluator_version: string;
  status: EvalStatus;
  score: number | null;
  passed: boolean | null;
  reason: string | null;
  details: unknown;
  judge_model: string | null;
  raw_score: number | null;
  created_at: string;
};

export type RunDetail = {
  id: string;
  experiment_name: string;
  case_key: string;
  trial_idx: number;
  status: RunStatus;
  input: unknown;
  expected: unknown;
  output: unknown;
  error: string | null;
  started_at: string;
  ended_at: string;
  latency_ms: number;
  total_tokens: number | null;
  total_cost: number | null;
  cost_partial: boolean;
  tags: string[];
  spans: SpanNode[];
  evaluations: Evaluation[];
};

export type EvaluatorComparison = {
  name: string;
  gated: boolean;
  n: number;
  baseline_mean: number | null;
  candidate_mean: number | null;
  mean_delta: number | null;
  ci_low: number | null;
  ci_high: number | null;
  ci_reliable: boolean;
  regressed: boolean;
  improved: boolean;
};

export type CaseDelta = {
  case_key: string;
  evaluator: string;
  baseline_score: number;
  candidate_score: number;
  delta: number;
  baseline_run_id: string | null;
  candidate_run_id: string | null;
};

export type Pair = {
  baseline: number | null;
  candidate: number | null;
};

export type CompareReport = {
  baseline: string;
  candidate: string;
  tolerance: number;
  common_cases: number;
  missing_in_candidate: string[];
  missing_in_baseline: string[];
  warnings: string[];
  evaluators: EvaluatorComparison[];
  regressed_cases: CaseDelta[];
  improved_cases: CaseDelta[];
  cost: Pair;
  cost_partial: boolean;
  latency_p95_ms: Pair;
  gate: { failed: boolean; reasons: string[]; exit_code: number };
};
