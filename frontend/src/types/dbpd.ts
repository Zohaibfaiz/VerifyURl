export interface JobStatus {
  job_id?: string
  kind?: string
  status: 'idle' | 'queued' | 'running' | 'completed' | 'failed'
  step?: string
  step_label?: string
  percent: number
  message: string
  logs?: string[]
  error?: string | null
  result?: any
  created_at?: string
}

export interface DatasetInfo {
  key: string
  display: string
  builtin: boolean
  downloaded: boolean
  source_url: string | null
  expected_rows: number | null
  optional: boolean
  notes: string
  processed: boolean
  mapping?: Record<string, any> | null
  detected?: Record<string, any> | null
  raw_rows?: number
  rows?: number
  phishing?: number
  benign?: number
  phishing_pct?: number
  missing_url?: number
  duplicate_urls?: number
  imbalance_ratio?: number
  is_imbalanced?: boolean
  unique_domains?: number
  has_timestamp?: boolean
}

export interface FSSFeature {
  rank: number
  feature: string
  group?: string
  description?: string
  fss: number
  core_score: number
  direction_consistency: number
  n_informative_datasets: number
  majority_direction: number
  mean_effect: number
  min_effect: number
  max_effect: number
  effect_ratio: number
  effect_stability: number
  temporal_stability: number | null
  temporal_available: boolean
  domain_sensitivity: number | null
  fss_percentile_threshold: number
  category: 'High' | 'Medium' | 'Low'
  verdict: 'STABLE' | 'SHORTCUT'
  flags: string[]
  flag_text?: string
  explanation: string
  [key: string]: any
}

export interface CrossDatasetRow {
  model: string
  model_name: string
  train: string
  test: string
  scenario: 'in_distribution' | 'cross_dataset'
  tag: 'baseline' | 'debiased' | 'weighted'
  n_features: number
  n_train: number
  overlap_removed: number
  train_seconds: number
  accuracy: number
  precision: number
  recall: number
  f1: number
  fpr: number
  fnr: number
  balanced_accuracy: number
  roc_auc: number | null
  pr_auc: number | null
  tn: number
  fp: number
  fn: number
  tp: number
  n: number
  accuracy_ci_low?: number | null
  accuracy_ci_high?: number | null
  f1_ci_low?: number | null
  f1_ci_high?: number | null
  roc_auc_ci_low?: number | null
  roc_auc_ci_high?: number | null
}

export interface AttackRow {
  attack_mode: 'fixed' | 'adaptive'
  model: string
  model_name: string
  train: string
  test: string
  k: number
  n_phishing: number
  flipped_features_baseline: string
  flipped_features_debiased: string
  debiased_uses_n_flipped: number
  baseline_original_detection: number
  baseline_manipulated_detection: number
  baseline_evasion: number
  baseline_induced_evasion: number
  debiased_original_detection: number
  debiased_manipulated_detection: number
  debiased_evasion: number
  debiased_induced_evasion: number
  evasion_drop: number
  induced_evasion_drop: number
}

export interface PredictResponse {
  url: string
  prediction: 'phishing' | 'benign'
  phishing_probability: number
  confidence: number
  explanation_method: string
  top_contributions: {
    feature: string
    value: number
    contribution: number
    direction: 'phishing' | 'benign'
    description: string
  }[]
  n_features_used: number
  model: string
  run_id: string
  baseline_model: {
    prediction: 'phishing' | 'benign'
    phishing_probability: number
    confidence: number
    n_features_used: number
    top_contributions: any[]
  }
  features: { feature: string; value: number; used_by_debiased_model: boolean }[]
  note: string
}
