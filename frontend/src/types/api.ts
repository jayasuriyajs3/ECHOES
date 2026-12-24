export type AssessmentCategory =
  | 'KNOWN'
  | 'AMBIGUOUS'
  | 'POTENTIALLY_UNFAMILIAR'
  | 'NOISE'
  | 'INSUFFICIENT_EVIDENCE';

export type PriorityLevel = 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';

export interface ApiEnvelope<T> {
  success: boolean;
  request_id: string;
  timestamp: string;
  session_id: string | null;
  data: T;
}

export interface ApiErrorEnvelope {
  success: false;
  request_id: string;
  timestamp: string;
  error: {
    code: string;
    message: string;
    details?: unknown;
  };
}

export interface HealthData {
  status: string;
  service: string;
  version: string;
  environment: string;
  inference_runtime?: string;
  torch_version: string;
}

export interface ReadyData {
  ready: boolean;
  database_connected: boolean;
  database_backend?: string;
  artifacts_verified: boolean;
  verified_artifact_count: number;
  models_loaded: {
    image: boolean;
    audio: boolean;
  };
  device: string;
  inference_runtime?: string;
}

export interface SpeciesItem {
  species_code: string;
  class_idx: number;
  common_name: string;
  scientific_name: string;
  order: string;
  family: string;
  role: string;
}

export interface SpeciesResponseData {
  region_focus: string[];
  total_known_species: number;
  open_set_categories: AssessmentCategory[];
  species: SpeciesItem[];
}

export interface ModelInfoData {
  device: string;
  num_known_classes: number;
  classes: string[];
  image_model: {
    architecture: string;
    checkpoint: string;
    temperature: number;
    input_size: number[];
    open_set_thresholds: Record<string, unknown>;
  };
  audio_model: {
    architecture: string;
    checkpoint: string;
    temperature: number;
    sample_rate_hz: number;
    n_mels: number;
    segment_duration_sec: number;
    open_set_thresholds: Record<string, unknown>;
  };
  ecological_lookup: {
    source: string;
    unfamiliar_profiles_blocked: boolean;
  };
  explanation_provider: {
    configured_mode: string;
    active_provider: string;
    adaption_ai_connected: boolean;
    adaption_dataset_validation?: {
      available: boolean;
      dataset_name?: string;
      dataset_id?: string;
      adaption_inference_model_connected?: boolean;
      fine_tuning_started?: boolean;
      platform_reported_metrics?: Record<string, unknown>;
      locally_measured_metrics?: Record<string, unknown>;
      fine_tuning_readiness?: Record<string, unknown>;
      final_curated_dataset?: {
        available?: boolean;
        composition?: {
          original_training_total?: number;
          baseline_retained?: number;
          enhanced_incorporated?: number;
          final_dataset_total?: number;
        };
        validation?: {
          unique_contexts?: number;
          duplicate_contexts?: number;
          holdout_rows?: number;
          holdout_leakage_count?: number;
          valid_chat_records?: number;
        };
        fine_tuning_readiness?: {
          ready_for_offline_sft?: boolean;
          dataset_enhancement_only?: boolean;
          recommended_export_format?: string;
        };
      };
    };
  };
}

export interface SpeciesPrediction {
  species_code: string;
  common_name: string;
  scientific_name: string;
  calibrated_prob: number;
  raw_prob: number;
}

export interface QualityReport {
  decoding_status: string;
  severity: 'OK' | 'CAUTION' | 'POOR' | 'CORRUPTED';
  flags: string[];
  metrics: Record<string, number | string | null>;
}

export interface AudioSegmentStats {
  total_segments: number;
  usable_non_silent_segments: number;
  silent_segments: number;
  segment_agreement_ratio: number;
  segment_disagreement_score: number;
  segment_mean_entropy: number;
  segment_unique_top1_classes: number;
  has_segment_disagreement: boolean;
}

export interface ModalityPrediction {
  modality: 'image' | 'audio';
  status: 'OK' | 'MISSING' | 'ERROR';
  source_path: string | null;
  predicted_species: string | null;
  common_name: string | null;
  scientific_name: string | null;
  top3_predictions: SpeciesPrediction[];
  calibrated_confidence: number | null;
  raw_confidence: number | null;
  margin_top1_vs_top2: number | null;
  entropy: number | null;
  normalized_entropy: number | null;
  raw_logits: number[] | null;
  embedding_dim: number | null;
  nearest_prototype_species: string | null;
  max_prototype_cosine_similarity: number | null;
  prototype_cosine_distance: number | null;
  predicted_class_cosine_distance: number | null;
  audio_segment_stats: AudioSegmentStats | null;
  quality: QualityReport;
  temperature_used: number | null;
  latency_ms: number | null;
  checkpoint_path: string | null;
  error_message: string | null;
}

export interface OpenSetDecision {
  modality: 'image' | 'audio';
  assessment: AssessmentCategory;
  novelty_score: number;
  confidence_uncertainty: number;
  entropy_component: number;
  prototype_distance_component: number;
  calibrated_confidence: number;
  margin_top1_vs_top2: number;
  prototype_cosine_distance: number;
  thresholds_used: Record<string, unknown>;
  reasons: string[];
}

export interface EcologicalSummary {
  species_code: string | null;
  interpretation: string;
  geographic_support: string;
  seasonal_support: string;
  elevation_compatibility: string;
  habitat_support: string;
  reference_sample_size: number;
  data_completeness: Record<string, number>;
  supporting_evidence: string[];
  limitations: string[];
}

export interface InvestigationData {
  observation_id: string;
  assessment: AssessmentCategory;
  candidate_species: string | null;
  common_name: string | null;
  scientific_name: string | null;
  top3_per_modality: Record<string, SpeciesPrediction[]>;
  top_three_candidates?: Record<string, SpeciesPrediction[]>;
  confidence: number;
  uncertainty_entropy: number;
  uncertainty_margin: number;
  image_evidence: ModalityPrediction | null;
  audio_evidence: ModalityPrediction | null;
  image_open_set: OpenSetDecision | null;
  audio_open_set: OpenSetDecision | null;
  ecological_plausibility: EcologicalSummary | null;
  evidence_agreement: string;
  investigation_priority: PriorityLevel;
  explanation: string;
  explanation_source: string;
  recommended_next_action: string;
  model_and_threshold_provenance: Record<string, unknown>;
  warnings: string[];
  created_at?: string;
  latitude?: number | null;
  longitude?: number | null;
  location_name?: string | null;
  observation_timestamp?: string | null;
  user_notes?: string | null;
  processing_time_ms?: number;
  duplicate_detected?: boolean;
  duplication_status?: string;
  is_duplicate?: boolean;
  is_independent_evidence?: boolean;
  duplicate_of_observation_id?: string | null;
  existing_observation_id?: string;
  duplicate_message?: string;
  existing_observation?: {
    observation_id: string;
    created_at: string;
    assessment: AssessmentCategory;
    candidate_species: string | null;
    common_name: string | null;
    scientific_name: string | null;
    confidence: number;
    investigation_priority: PriorityLevel;
    location_name: string | null;
  };
  near_duplicate_warning?: {
    matching_observation_id: string;
    hamming_distance: number;
  };
  reused_modalities?: Record<string, string>;
  evidence_fingerprint?: string | null;
  image_sha256?: string | null;
  audio_sha256?: string | null;
}

export interface ObservationListItem {
  observation_id: string;
  created_at: string;
  modality: 'image' | 'audio' | 'multimodal';
  image_filename: string | null;
  audio_filename: string | null;
  location_name: string | null;
  observation_timestamp: string | null;
  assessment: AssessmentCategory;
  candidate_species: string | null;
  common_name: string | null;
  scientific_name: string | null;
  confidence: number;
  evidence_agreement: string;
  investigation_priority: PriorityLevel;
  recommended_action: string;
  processing_time_ms: number;
  duplication_status?: string;
  is_duplicate?: boolean;
  is_independent_evidence?: boolean;
  duplicate_of_observation_id?: string | null;
}

export interface PaginatedObservationsData {
  total: number;
  limit: number;
  offset: number;
  items: ObservationListItem[];
}

export interface DashboardSummaryData {
  total_observations: number;
  total_investigations?: number;
  independent_evidence_records?: number;
  duplicate_submissions?: number;
  known_observations: number;
  potentially_unfamiliar_observations: number;
  ambiguous_observations: number;
  noise_observations: number;
  insufficient_evidence_observations: number;
  high_priority_investigations: number;
  unfamiliar_clusters_count: number;
  recurring_unfamiliar_clusters_count: number;
  active_alerts_count: number;
  unique_known_species_count?: number;
  uploaded_files_count?: number;
  average_inference_time_ms: number;
  modality_usage: {
    image_only: number;
    audio_only: number;
    multimodal: number;
  };
  priority_distribution?: Record<PriorityLevel, number>;
}

export interface SpeciesDistributionItem {
  species_code: string;
  common_name: string;
  scientific_name: string;
  count: number;
  mean_confidence: number;
}

export interface PriorityDistributionItem {
  priority: PriorityLevel;
  count: number;
}

export interface SpeciesDistributionBundle {
  species: SpeciesDistributionItem[];
  unfamiliar_references: SpeciesDistributionItem[];
  priority_distribution: PriorityDistributionItem[];
}

export type BackendConnectionPhase =
  | 'connecting'
  | 'starting'
  | 'verifying'
  | 'ready'
  | 'temporarily_unavailable'
  | 'failed';

export interface AssessmentDistributionItem {
  assessment: AssessmentCategory;
  count: number;
}

export interface TimelineItem {
  date: string;
  total: number;
  known: number;
  potentially_unfamiliar: number;
  ambiguous: number;
  noise: number;
  insufficient_evidence: number;
}

export interface UnfamiliarCluster {
  cluster_id: string;
  modality: 'image' | 'audio';
  num_related_observations: number;
  is_recurring_group: boolean;
  mean_cosine_similarity: number;
  min_pairwise_cosine_similarity: number;
  representative_observation_id: string;
  observation_ids: string[];
  timestamps: Array<string | null>;
  similarity_evidence: string;
  investigation_recommendation: string;
}

export interface AlertItem {
  alert_id: number;
  observation_id: string;
  priority: PriorityLevel;
  assessment: AssessmentCategory;
  candidate_species: string | null;
  title: string;
  message: string;
  is_acknowledged: boolean;
  created_at: string;
}

export interface ReportMetadataData {
  observation_id: string;
  created_at: string;
  location_name: string | null;
  observation_timestamp: string | null;
  user_notes: string | null;
  download_url: string;
  report: InvestigationData;
}

export interface ApproachEvalMetrics {
  evaluated_count: number;
  valid_json_rate_raw?: number;
  valid_json_rate_cleaned?: number;
  required_schema_compliance_rate?: number;
  guardrail_pass_rate?: number;
  assessment_agreement?: number;
  candidate_species_agreement?: number;
  investigation_priority_agreement_canonical?: number;
  recommended_action_agreement_exact?: number;
  recommended_action_agreement_family?: number;
  macro_precision?: number;
  macro_recall?: number;
  macro_f1?: number;
  unsupported_species_claim_rate?: number;
  invented_or_mismatched_confidence_rate?: number;
  unsupported_ecological_claim_rate?: number;
  missing_evidence_handling_rate?: number;
  unsupported_discovery_claim_rate?: number;
  generation_failure_or_fallback_rate?: number;
  avg_latency_ms?: number;
  p50_latency_ms?: number;
  p95_latency_ms?: number;
  peak_gpu_memory_mb?: number;
  scientific_consistency_score?: number;
}

export interface RepresentativeEvalExample {
  example_index: number;
  modality: string;
  reference_assessment: string;
  reference_species: string | null;
  calibrated_confidence: number | null;
  ecological_interpretation: string | null;
  deterministic: {
    assessment: string;
    species: string | null;
    passed_guardrails: boolean;
    summary: string;
  };
  base_gemma: {
    assessment: string | null;
    species: string | null;
    valid_json: boolean;
    passed_guardrails: boolean;
    rejection_reasons: string[];
    summary: string;
  };
  adaption_finetuned: {
    assessment: string | null;
    species: string | null;
    valid_json: boolean;
    passed_guardrails: boolean;
    rejection_reasons: string[];
    summary: string;
  };
}

export interface AdaptionEvaluationData {
  statuses: {
    dataset_adaptation_completed: boolean;
    model_training_completed: boolean;
    offline_evaluation_completed: boolean;
    pilot_evaluation_completed?: boolean;
    full_holdout_evaluation_completed?: boolean;
    evaluation_status?: string;
    live_inference_connected: boolean;
    deterministic_fallback_active: boolean;
  };
  active_explanation_provider: string;
  configured_explanation_mode: string;
  hosted_inference_available: boolean;
  local_evaluation_available: boolean;
  training_overview: {
    completed: boolean;
    run_id?: string;
    dataset_id?: string;
    model_name?: string;
    base_model?: string;
    fine_tuning_method?: string;
    lora_r?: number;
    lora_alpha?: number;
    learning_rate?: number;
    epochs?: number;
    platform_reported_win_rate?: number;
    completed_at_utc?: string;
    adapter_downloaded?: boolean;
    hosted_inference_available?: boolean;
  };
  dataset_pipeline: {
    original_training_examples: number;
    adaption_generated_records: number;
    enhanced_records_accepted: number;
    rejected_records_excluded: number;
    baseline_records_retained: number;
    final_curated_training_examples: number;
    isolated_evaluation_examples: number;
  };
  training_curve: Array<{
    step: number;
    epoch: number;
    loss?: number;
    eval_loss?: number;
    learning_rate?: number;
  }>;
  offline_evaluation: {
    completed: boolean;
    evaluation_status?: string;
    evaluated_records_count?: number;
    pending_records_count?: number;
    generated_at_utc?: string;
    holdout_total_records?: number;
    platform_reported_win_rate?: number;
    approaches?: {
      deterministic?: ApproachEvalMetrics;
      base_gemma_3_4b?: ApproachEvalMetrics;
      adaption_finetuned_lora?: ApproachEvalMetrics;
    };
    representative_examples?: RepresentativeEvalExample[];
    runtime_load_status?: Record<string, unknown>;
  };
}

export interface GhostRegionalWavePoint {
  wave: 'W0' | 'W1' | 'W2' | 'W3';
  true_occupancy: number | null;
  estimated_occupancy: number;
  ci95_low: number;
  ci95_high: number;
  raw_detection_rate: number;
  effort_fraction: number;
  outage_fraction: number;
  f2_fraction: number;
  canopy_fraction: number;
  fragmentation: number;
  disturbance_index: number;
  water_availability: number;
  mean_entropy_nats: number;
}

export interface GhostRegionalTrendsData {
  CAL: Record<'CENTRAL' | 'NORTH' | 'SOUTH', GhostRegionalWavePoint[]>;
  BLIND: Record<'CENTRAL' | 'NORTH' | 'SOUTH', GhostRegionalWavePoint[]>;
  note: string;
}

export interface GhostInsightItem {
  region: 'NORTH' | 'SOUTH' | 'CENTRAL';
  headline: string;
  pattern_type: string;
  evidence: string;
  interpretation: string;
  uncertainty: string;
  recommended_action: string;
}

export interface GhostModelMetricRow {
  model_name: string;
  algorithm: string;
  features_used: string;
  validation_strategy: string;
  log_loss: number;
  brier_score: number;
  ece: number;
  roc_auc: number;
  pr_auc: number;
  accuracy_at_05: number;
  f1_at_05: number;
  region_wave_trend_mae: number;
  local_loss_roc_auc: number;
  cv_inference_sec: number;
  peak_rss_mb: number;
  limitations: string;
}

export interface GhostModelComparisonData {
  models: GhostModelMetricRow[];
  improvement_m3_vs_m1: {
    log_loss_reduction_pct: number;
    brier_reduction_pct: number;
    roc_auc_gain: number;
    trend_mae_reduction_pct: number;
  };
  metric_caveat: string;
}

export interface GhostSpeciesRiskRow {
  species_id: string;
  guild: string;
  conservation_weight: number;
  audio_suitability: number;
  camera_suitability: number;
  w0_occupancy: number;
  w3_occupancy: number;
  estimated_change: number;
  local_loss_probability: number;
  uncertainty_entropy: number;
  posterior_std: number;
  recommendation: string;
}

export interface GhostAuditSiteRow {
  site_id: string;
  region: 'CENTRAL' | 'NORTH' | 'SOUTH';
  audit_cost: number;
  selected: number;
  utility_score: number;
  utility_per_cost: number;
  expected_local_losses: number;
  weighted_expected_losses: number;
  mean_entropy: number;
  mean_outage_frac: number;
  mean_f2_frac: number;
}

export interface GhostAuditPlanData {
  budget_total: number;
  budget_used: number;
  budget_remaining: number;
  selected_sites_count: number;
  min_sites_per_region: number;
  region_counts: Record<'CENTRAL' | 'NORTH' | 'SOUTH', number>;
  region_costs: Record<'CENTRAL' | 'NORTH' | 'SOUTH', number>;
  constraints_satisfied: boolean;
  total_utility: number;
  optimization_explanation: string;
  selected_sites: GhostAuditSiteRow[];
}

export interface GhostSummaryResponseData {
  mission: string;
  subtitle: string;
  event_label: string;
  summary: {
    total_sites: number;
    cal_sites: number;
    blind_sites: number;
    species_monitored: number;
    survey_waves: number;
    clean_surveys: number;
    clean_detector_records: number;
    cal_labelled_observations: number;
    blind_predictions_count: number;
    selected_model: string;
    selected_model_id: string;
    cal_cv_accuracy: number;
    roc_auc: number;
    pr_auc: number;
    log_loss: number;
    brier_score: number;
    ece: number;
    trend_mae: number;
    verification_sites_selected: number;
    budget_total: number;
    budget_used: number;
    budget_remaining: number;
    submission_checks_passed: number;
    submission_checks_total: number;
    blind_evaluated: boolean;
  };
  data_quality: {
    total_duplicates_resolved: number;
    total_hab_oob: number;
    total_surv_oob: number;
    total_det_oob: number;
    structural_outage_surveys: number;
    detector_structural_outage_rows: number;
    raw_join_mismatch_before_norm: number;
    raw_join_mismatch_after_norm: number;
    percentage_string_scores_fixed: number;
    boolean_string_detections_fixed: number;
    duplicates_removed: Record<string, number>;
    rows_after_dedup: Record<string, number>;
  };
  methodology_steps: Array<{ id: string; title: string; summary: string }>;
}
