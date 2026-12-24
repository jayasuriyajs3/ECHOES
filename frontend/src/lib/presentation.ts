import {
  AssessmentCategory,
  AudioSegmentStats,
  EcologicalSummary,
  InvestigationData,
  ModalityPrediction,
} from '../types/api';

const RECOMMENDATION_LABELS: Record<string, string> = {
  LOG_KNOWN_SPECIES_OBSERVATION: 'Record this observation in the wildlife monitoring registry.',
  LOG_KNOWN_SPECIES_WITH_ECOLOGICAL_COVERAGE_CAVEAT:
    'Record this observation in the wildlife monitoring registry and note limited regional reference coverage.',
  CLUSTER_AND_ESCALATE_FOR_EXPERT_TAXONOMIC_VERIFICATION:
    'Compare this observation with similar unfamiliar detections and request specialist verification.',
  ROUTE_TO_UNFAMILIAR_CLUSTER_AND_EXPERT_REVIEW:
    'Group this observation with similar unfamiliar detections and schedule specialist review.',
  EXPERT_VERIFICATION_OF_CROSS_MODAL_OR_ECOLOGICAL_CONFLICT:
    'Request expert review to resolve conflicting evidence.',
  REQUEST_COMPLEMENTARY_MODALITY_OR_SEGMENT_REVIEW:
    'Collect a complementary photo or recording and review the strongest acoustic segments.',
  INSPECT_SENSOR_HEALTH_AND_REACQUIRE_MEDIA:
    'Inspect camera or microphone quality and acquire clearer field media.',
  ARCHIVE_AS_ENVIRONMENTAL_NOISE_AND_EXCLUDE_FROM_SPECIES_COUNTS:
    'Archive as environmental noise and exclude from species counts.',
};

const AGREEMENT_LABELS: Record<string, string> = {
  AGREE_KNOWN: 'Visual & acoustic agreement',
  AGREE_SPECIES_MIXED_CERTAINTY: 'Same candidate (mixed certainty)',
  AGREE_SPECIES_BOTH_UNCERTAIN: 'Same candidate (both uncertain)',
  AGREE_SPECIES_ECOLOGY_CONFLICT: 'Sensor agreement (ecology conflict)',
  AGREE_NOISE: 'Both modalities rejected as noise',
  AGREE_POTENTIALLY_UNFAMILIAR: 'Both modalities flagged unfamiliar',
  DISAGREE_MULTIMODAL: 'Conflicting visual & acoustic candidates',
  DISAGREE_QUALITY_WEIGHTED: 'Disagreement (quality-weighted review)',
  CONFLICT_KNOWN_VS_UNFAMILIAR: 'Known vs. unfamiliar conflict',
  CONFLICT_BORDERLINE_AUDIO_NOISE_VS_IMAGE: 'Borderline acoustic vs. visual conflict',
  UNFAMILIAR_FLAGGED_IN_ONE_MODALITY: 'Unfamiliar signal in one modality',
  SINGLE_MODALITY_IMAGE_ONLY: 'Photograph only',
  SINGLE_MODALITY_AUDIO_ONLY: 'Audio recording only',
  SINGLE_MODALITY_IMAGE_ONLY_ECOLOGY_CONFLICT: 'Photograph only (ecology conflict)',
  SINGLE_MODALITY_AUDIO_ONLY_ECOLOGY_CONFLICT: 'Audio only (ecology conflict)',
  IMAGE_VALID_AUDIO_NON_BIOLOGICAL: 'Photograph valid; audio excluded as noise',
  AUDIO_VALID_IMAGE_NON_BIOLOGICAL: 'Audio valid; photograph excluded',
  BOTH_INSUFFICIENT: 'Both modalities insufficient',
  NO_VALID_MEDIA: 'No readable media',
};

const DISAGREEMENT_AGREEMENTS = new Set([
  'DISAGREE_MULTIMODAL',
  'DISAGREE_QUALITY_WEIGHTED',
  'CONFLICT_BORDERLINE_AUDIO_NOISE_VS_IMAGE',
  'CONFLICT_KNOWN_VS_UNFAMILIAR',
]);

export const METRIC_TOOLTIPS = {
  calibratedConfidence:
    'Post-calibration probability estimate for the top known class after temperature scaling on validation data.',
  rawConfidence:
    'Unadjusted softmax output before temperature calibration; often overconfident compared to calibrated probability.',
  margin:
    'Difference between the top-ranked and second-ranked calibrated class probabilities within a single model. Not applicable when modalities disagree.',
  entropy:
    'Shannon uncertainty across all 10 known classes (0.00 = concentrated on one class; ~2.30 = uniform across 10 classes).',
  cosineDistance:
    'Geometric distance (1 - cosine similarity) between the sample embedding and the nearest known species prototype.',
  noveltyScore:
    'Weighted open-set distance metric combining confidence uncertainty, normalized entropy, and scaled prototype distance. It is an unbounded numeric score, not a percentage.',
  prototypeSimilarity:
    'Cosine similarity [-1 to 1] between the 1280-D sample embedding and the closest known species centroid.',
  segmentConsistency:
    'Share of usable non-silent 5-second audio segments that agree on the top predicted species. Requires at least 2 usable segments.',
  temperatureCalibration:
    'Scalar temperature T > 1 softens raw model logits to align confidence percentages with empirical accuracy.',
};

export function formatExplanationSource(source?: string | null): string {
  const s = (source || '').trim().toLowerCase();
  if (s === 'adaption_ai_gemma_lora' || s === 'adaption_ai_inference') {
    return 'Adaption AI Fine-Tuned Gemma';
  }
  if (s.includes('fallback')) {
    return 'Deterministic Fallback';
  }
  return 'ECHOES Scientific Evidence Engine';
}

export function formatRecommendation(actionEnum?: string | null): string {
  if (!actionEnum) {
    return 'Review this observation with a regional wildlife specialist.';
  }
  const raw = actionEnum.trim();
  const key = raw.toUpperCase();
  if (RECOMMENDATION_LABELS[key]) {
    return RECOMMENDATION_LABELS[key];
  }
  if (!raw.includes('_') && raw.includes(' ')) {
    return raw.endsWith('.') ? raw : `${raw}.`;
  }
  const words = key
    .split('_')
    .filter(Boolean)
    .map((w) => w.toLowerCase());
  if (words.length === 0) {
    return 'Review this observation with a regional wildlife specialist.';
  }
  const joined = words.join(' ');
  return `${joined.charAt(0).toUpperCase()}${joined.slice(1)}.`;
}

export function formatAgreementLabel(agreement?: string | null): string {
  if (!agreement) return 'Unavailable';
  return AGREEMENT_LABELS[agreement] || agreement.replace(/_/g, ' ').toLowerCase();
}

export function hasCrossModalDisagreement(result: {
  evidence_agreement?: string;
  image_evidence?: ModalityPrediction | null;
  audio_evidence?: ModalityPrediction | null;
}): boolean {
  if (result.evidence_agreement && DISAGREEMENT_AGREEMENTS.has(result.evidence_agreement)) {
    return true;
  }
  const img = result.image_evidence;
  const aud = result.audio_evidence;
  return Boolean(
    img?.status === 'OK' &&
      aud?.status === 'OK' &&
      img.predicted_species &&
      aud.predicted_species &&
      img.predicted_species !== aud.predicted_species
  );
}

export function isMarginApplicable(result: {
  assessment: AssessmentCategory;
  evidence_agreement?: string;
  image_evidence?: ModalityPrediction | null;
  audio_evidence?: ModalityPrediction | null;
}): boolean {
  if (result.assessment === 'NOISE' || result.assessment === 'INSUFFICIENT_EVIDENCE') {
    return false;
  }
  return !hasCrossModalDisagreement(result);
}

function formatCandidatePair(ev?: ModalityPrediction | null): string | null {
  if (!ev || ev.status !== 'OK') return null;
  const name = ev.common_name || ev.predicted_species;
  if (!name) return null;
  if (typeof ev.calibrated_confidence === 'number') {
    return `${name} — ${(ev.calibrated_confidence * 100).toFixed(1)}%`;
  }
  return name;
}

export interface PresentedOutcome {
  statusLabel: string;
  primaryHeading: string;
  secondaryHeading: string;
  confidenceLabel: string;
  confidenceText: string;
  marginApplicable: boolean;
  cautionBanner: string | null;
  closestReferenceLabel: string | null;
  closestReferenceText: string | null;
  visualCandidateText: string | null;
  acousticCandidateText: string | null;
  isDisagreement: boolean;
  recommendedActionText: string;
  insufficientReasons: string[];
}

export function presentInvestigationOutcome(result: InvestigationData): PresentedOutcome {
  const assess = result.assessment;
  const common = result.common_name || result.candidate_species;
  const sci = result.scientific_name || '';
  const disagree = hasCrossModalDisagreement(result);
  const actionText = formatRecommendation(result.recommended_next_action);

  if (assess === 'KNOWN') {
    return {
      statusLabel: 'Known Species',
      primaryHeading: common || 'Known Species',
      secondaryHeading: sci || 'Verified baseline species',
      confidenceLabel: 'Calibrated Identification Confidence',
      confidenceText: `${(result.confidence * 100).toFixed(1)}%`,
      marginApplicable: true,
      cautionBanner: null,
      closestReferenceLabel: null,
      closestReferenceText: null,
      visualCandidateText: formatCandidatePair(result.image_evidence),
      acousticCandidateText: formatCandidatePair(result.audio_evidence),
      isDisagreement: false,
      recommendedActionText: actionText,
      insufficientReasons: [],
    };
  }

  if (assess === 'POTENTIALLY_UNFAMILIAR') {
    const refText = common && sci ? `${common} (${sci})` : common || null;
    return {
      statusLabel: 'Potentially Unfamiliar',
      primaryHeading: 'Potentially Unfamiliar Species',
      secondaryHeading: 'Outside the known species reference distribution',
      confidenceLabel: 'Closest Reference Confidence',
      confidenceText: `${(result.confidence * 100).toFixed(1)}%`,
      marginApplicable: !disagree,
      cautionBanner:
        'This observation differs from the known reference species. Specialist verification is required before any taxonomic conclusion.',
      closestReferenceLabel: 'Closest Known Reference',
      closestReferenceText: refText,
      visualCandidateText: formatCandidatePair(result.image_evidence),
      acousticCandidateText: formatCandidatePair(result.audio_evidence),
      isDisagreement: disagree,
      recommendedActionText: actionText,
      insufficientReasons: [],
    };
  }

  if (assess === 'NOISE') {
    const hasImg = result.image_evidence?.status === 'OK';
    const hasAud = result.audio_evidence?.status === 'OK';
    const secondary =
      hasAud && !hasImg
        ? 'No reliable target bird call identified'
        : hasImg && !hasAud
        ? 'No reliable target wildlife subject identified in photograph'
        : 'No reliable target bird call or visual wildlife subject identified';
    return {
      statusLabel: 'Environmental Noise',
      primaryHeading: 'Environmental Noise Detected',
      secondaryHeading: secondary,
      confidenceLabel: 'Signal Status',
      confidenceText: 'Not applicable',
      marginApplicable: false,
      cautionBanner: null,
      closestReferenceLabel: null,
      closestReferenceText: null,
      visualCandidateText: null,
      acousticCandidateText: null,
      isDisagreement: false,
      recommendedActionText: actionText,
      insufficientReasons: [],
    };
  }

  if (assess === 'INSUFFICIENT_EVIDENCE') {
    const reasons = [
      ...(result.image_open_set?.reasons || []),
      ...(result.audio_open_set?.reasons || []),
    ];
    return {
      statusLabel: 'Insufficient Evidence',
      primaryHeading: 'Insufficient Evidence',
      secondaryHeading: 'Additional or higher-quality evidence required',
      confidenceLabel: 'Identification Confidence',
      confidenceText: 'Not applicable',
      marginApplicable: false,
      cautionBanner: null,
      closestReferenceLabel: null,
      closestReferenceText: null,
      visualCandidateText: null,
      acousticCandidateText: null,
      isDisagreement: false,
      recommendedActionText: actionText,
      insufficientReasons: reasons,
    };
  }

  // AMBIGUOUS
  const leadingRef = common && sci ? `${common} (${sci})` : common || null;
  return {
    statusLabel: 'Requires Review',
    primaryHeading: disagree ? 'Conflicting Wildlife Evidence' : 'Identification Requires Review',
    secondaryHeading: disagree
      ? 'Identification Requires Review — visual and acoustic candidates disagree'
      : 'Uncertainty or signal quality requires verification before confirmation',
    confidenceLabel: leadingRef ? 'Leading Candidate Confidence' : 'Identification Confidence',
    confidenceText: `${(result.confidence * 100).toFixed(1)}%`,
    marginApplicable: !disagree,
    cautionBanner: null,
    closestReferenceLabel: leadingRef ? 'Leading Candidate' : null,
    closestReferenceText: leadingRef,
    visualCandidateText: formatCandidatePair(result.image_evidence),
    acousticCandidateText: formatCandidatePair(result.audio_evidence),
    isDisagreement: disagree,
    recommendedActionText: actionText,
    insufficientReasons: [],
  };
}

export function presentListHeading(item: {
  assessment: AssessmentCategory;
  common_name: string | null;
  candidate_species: string | null;
  scientific_name: string | null;
  evidence_agreement?: string;
}): { title: string; subtitle: string | null } {
  const ref = item.common_name || item.candidate_species;
  if (item.assessment === 'KNOWN') {
    return { title: ref || 'Known Species', subtitle: item.scientific_name };
  }
  if (item.assessment === 'POTENTIALLY_UNFAMILIAR') {
    return {
      title: 'Potentially Unfamiliar Species',
      subtitle: ref ? `Closest known reference: ${ref}` : 'Outside known reference distribution',
    };
  }
  if (item.assessment === 'NOISE') {
    return {
      title: 'Environmental Noise Detected',
      subtitle: 'Excluded from species counts',
    };
  }
  if (item.assessment === 'INSUFFICIENT_EVIDENCE') {
    return {
      title: 'Insufficient Evidence',
      subtitle: 'Additional or clearer media required',
    };
  }
  const disagree = item.evidence_agreement ? DISAGREEMENT_AGREEMENTS.has(item.evidence_agreement) : false;
  return {
    title: disagree ? 'Conflicting Wildlife Evidence' : 'Identification Requires Review',
    subtitle: ref ? `Leading candidate: ${ref}` : 'Awaiting verification',
  };
}

export function formatAudioConsistency(seg?: AudioSegmentStats | null): string {
  if (!seg) return 'Not applicable';
  if (seg.usable_non_silent_segments <= 1) {
    return 'One usable segment. Cross-segment consistency cannot be established.';
  }
  return `${(seg.segment_agreement_ratio * 100).toFixed(0)}% across ${seg.usable_non_silent_segments} usable segments`;
}

export function presentEcologicalSummary(
  ecology: EcologicalSummary | null | undefined,
  assessment: AssessmentCategory
): {
  headline: string;
  seasonalText: string;
  elevationText: string;
  habitatText: string;
  showProminently: boolean;
} {
  if (!ecology) {
    return {
      headline:
        assessment === 'NOISE'
          ? 'Ecological lookup skipped because the signal was classified as environmental noise.'
          : 'Ecological lookup omitted (missing candidate species or geographic context). Missing reference records never prove species absence.',
      seasonalText: 'Seasonal evidence unavailable.',
      elevationText: 'Elevation information not provided.',
      habitatText: 'Habitat information not provided.',
      showProminently: assessment !== 'NOISE',
    };
  }

  let headline: string;
  if (assessment === 'NOISE') {
    headline = 'Ecological context applies only to a rejected noise candidate and is shown in Technical Details.';
  } else if (assessment === 'POTENTIALLY_UNFAMILIAR') {
    headline =
      'Ecological information applies to the closest known reference species. It does not establish the identity of this unfamiliar observation.';
  } else if (assessment === 'KNOWN' && ecology.geographic_support === 'SUPPORTED') {
    headline = 'Regional reference records support this species within the selected area.';
  } else if (assessment === 'AMBIGUOUS' && ecology.geographic_support === 'SUPPORTED') {
    headline = 'Regional reference records support the candidate, but additional evidence is required.';
  } else if (ecology.interpretation === 'UNUSUAL') {
    headline = `Regional GBIF reference records flagged an unusual geographic or seasonal occurrence (${ecology.reference_sample_size} records).`;
  } else {
    headline = `Insufficient regional GBIF reference coverage (${ecology.reference_sample_size} records). Missing reference records never imply biological absence.`;
  }

  const seasonalText =
    ecology.seasonal_support === 'INSUFFICIENT_EVIDENCE' || ecology.seasonal_support === 'INSUFFICIENT_REFERENCE_DATA'
      ? 'Seasonal evidence unavailable.'
      : ecology.seasonal_support;
  const elevationText =
    ecology.elevation_compatibility === 'NOT_PROVIDED' || ecology.elevation_compatibility === 'UNAVAILABLE'
      ? 'Elevation information not provided.'
      : ecology.elevation_compatibility;
  const habitatText =
    ecology.habitat_support === 'NOT_PROVIDED' || ecology.habitat_support === 'UNAVAILABLE'
      ? 'Habitat information not provided.'
      : ecology.habitat_support;

  return {
    headline,
    seasonalText,
    elevationText,
    habitatText,
    showProminently: assessment !== 'NOISE',
  };
}
