import React, { useState } from 'react';
import {
  Activity,
  Camera,
  ChevronDown,
  ChevronUp,
  Clock,
  Download,
  FileText,
  Globe2,
  Info,
  Mic,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import { downloadReportPdf } from '../lib/api';
import {
  formatAgreementLabel,
  formatAudioConsistency,
  formatExplanationSource,
  METRIC_TOOLTIPS,
  presentEcologicalSummary,
  presentInvestigationOutcome,
} from '../lib/presentation';
import { InvestigationData, ModalityPrediction, OpenSetDecision } from '../types/api';
import { AssessmentBadge, ErrorBanner, InfoTooltip, PriorityBadge, QualityBadge } from './Badges';
import { EcologicalMap } from './EcologicalMap';

interface Props {
  result: InvestigationData;
  allowPdfDownload?: boolean;
}

const ModalityPanel: React.FC<{
  title: string;
  icon: React.ReactNode;
  ev: ModalityPrediction | null;
  osDec: OpenSetDecision | null;
  overallNoise: boolean;
}> = ({ title, icon, ev, osDec, overallNoise }) => {
  if (!ev) {
    return (
      <div className="rounded-xl border border-dashed border-[#D3DBD0] bg-[#F8F9F6] p-4">
        <div className="flex items-center gap-2 text-sm font-semibold text-[#516256]">
          {icon}
          <span>{title}</span>
        </div>
        <p className="mt-2 text-xs text-[#6B7B70]">Not supplied for this observation.</p>
      </div>
    );
  }

  const hideNoiseCandidates = overallNoise || osDec?.assessment === 'NOISE';

  return (
    <div className="rounded-xl border border-[#DCE2D8] bg-white p-4 shadow-2xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2 text-sm font-semibold text-[#16241B]">
          {icon}
          <span>{title}</span>
          {ev.source_path && (
            <span className="font-mono-code max-w-[180px] truncate rounded bg-[#EFF2EC] px-1.5 py-0.5 text-[11px] font-normal text-[#516256]">
              {ev.source_path}
            </span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <QualityBadge severity={ev.quality.severity} />
          {osDec && <AssessmentBadge assessment={osDec.assessment} />}
        </div>
      </div>

      {/* Top 3 species candidates (hidden from prominent display when rejected as noise) */}
      {!hideNoiseCandidates && ev.top3_predictions.length > 0 ? (
        <div className="mt-3 space-y-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-[#516256]">
            Top-3 Calibrated Candidates
          </div>
          {ev.top3_predictions.map((cand, idx) => (
            <div key={cand.species_code} className="space-y-1">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-medium text-[#16241B]">
                  {idx + 1}. {cand.common_name}{' '}
                  <span className="italic text-[#516256]">({cand.scientific_name})</span>
                </span>
                <span className="font-mono-code text-xs text-[#1B5E3F]">
                  {(cand.calibrated_prob * 100).toFixed(1)}%
                  <span className="ml-1.5 text-[10px] text-[#6B7B70]">
                    (raw {(cand.raw_prob * 100).toFixed(1)}%)
                  </span>
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#EFF2EC]">
                <div
                  className={`h-full rounded-full ${idx === 0 ? 'bg-[#1B5E3F]' : 'bg-[#8CB39E]'}`}
                  style={{ width: `${Math.max(2, Math.min(100, cand.calibrated_prob * 100))}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      ) : hideNoiseCandidates ? (
        <div className="mt-3 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-3 text-xs text-[#475569]">
          Signal rejected as non-biological environmental noise. Rejected model candidates are available in Technical Details below.
        </div>
      ) : null}

      {/* Open-set & QA telemetry */}
      <div className="mt-4 grid grid-cols-2 gap-2.5 rounded-lg bg-[#F6F7F4] p-3 text-xs sm:grid-cols-3">
        <div>
          <span className="text-[#6B7B70]">
            Cosine Dist
            <InfoTooltip label="cosine distance" text={METRIC_TOOLTIPS.cosineDistance} />
          </span>
          <div className="font-mono-code font-medium text-[#16241B]">
            {ev.prototype_cosine_distance?.toFixed(4) ?? 'Not applicable'}
          </div>
        </div>
        <div>
          <span className="text-[#6B7B70]">
            Novelty Score
            <InfoTooltip label="novelty score" text={METRIC_TOOLTIPS.noveltyScore} />
          </span>
          <div className="font-mono-code font-medium text-[#16241B]">
            {osDec ? osDec.novelty_score.toFixed(3) : 'Not applicable'}
          </div>
        </div>
        <div>
          <span className="text-[#6B7B70]">Latency</span>
          <div className="font-mono-code font-medium text-[#16241B]">
            {ev.latency_ms ? `${ev.latency_ms.toFixed(1)} ms` : '—'}
          </div>
        </div>

        {ev.modality === 'image' ? (
          <>
            <div>
              <span className="text-[#6B7B70]">Dimensions</span>
              <div className="font-mono-code font-medium text-[#16241B]">
                {ev.quality.metrics.width ?? '?'}×{ev.quality.metrics.height ?? '?'}
              </div>
            </div>
            <div>
              <span className="text-[#6B7B70]">Blur (Laplacian)</span>
              <div className="font-mono-code font-medium text-[#16241B]">
                {typeof ev.quality.metrics.blur_laplacian_var === 'number'
                  ? ev.quality.metrics.blur_laplacian_var.toFixed(1)
                  : '—'}
              </div>
            </div>
            <div>
              <span className="text-[#6B7B70]">Brightness</span>
              <div className="font-mono-code font-medium text-[#16241B]">
                {typeof ev.quality.metrics.brightness_mean === 'number'
                  ? ev.quality.metrics.brightness_mean.toFixed(1)
                  : '—'}
              </div>
            </div>
          </>
        ) : (
          <>
            <div>
              <span className="text-[#6B7B70]">Usable Segments</span>
              <div className="font-mono-code font-medium text-[#16241B]">
                {ev.audio_segment_stats
                  ? `${ev.audio_segment_stats.usable_non_silent_segments} / ${ev.audio_segment_stats.total_segments}`
                  : '—'}
              </div>
            </div>
            <div className="col-span-2">
              <span className="text-[#6B7B70]">
                Segment Consistency
                <InfoTooltip label="segment consistency" text={METRIC_TOOLTIPS.segmentConsistency} />
              </span>
              <div className="font-medium text-[#16241B]">
                {formatAudioConsistency(ev.audio_segment_stats)}
              </div>
            </div>
            <div>
              <span className="text-[#6B7B70]">Centroid / Silence</span>
              <div className="font-mono-code font-medium text-[#16241B]">
                {typeof ev.quality.metrics.spectral_centroid_hz === 'number'
                  ? `${Math.round(ev.quality.metrics.spectral_centroid_hz)}Hz`
                  : '—'}{' '}
                / {ev.quality.metrics.silence_pct ?? 0}%
              </div>
            </div>
          </>
        )}
      </div>

      {osDec && osDec.reasons.length > 0 && (
        <p className="mt-2.5 text-xs leading-relaxed text-[#516256]">{osDec.reasons.join(' ')}</p>
      )}
    </div>
  );
};

const NumericGaugeRow: React.FC<{
  label: string;
  tooltip: string;
  value: number;
  threshold?: number;
  scaleMax: number;
  colorClass: string;
  decimals?: number;
}> = ({ label, tooltip, value, threshold, scaleMax, colorClass, decimals = 3 }) => {
  const pct = Math.max(2, Math.min(100, (value / scaleMax) * 100));
  const thrPct = threshold !== undefined ? Math.max(0, Math.min(100, (threshold / scaleMax) * 100)) : null;
  const above = threshold !== undefined ? value >= threshold : null;

  return (
    <div className="space-y-1">
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#516256]">
        <span>
          {label}
          <InfoTooltip label={label} text={tooltip} />
        </span>
        <span className="font-mono-code text-[#16241B]">
          {value.toFixed(decimals)}
          {threshold !== undefined && (
            <span className="ml-1.5 text-[#516256]">
              (thr {threshold.toFixed(decimals)} &bull;{' '}
              <strong className={above ? 'text-[#5B21B6]' : 'text-[#1B5E3F]'}>
                {above ? 'Above reference threshold' : 'Below reference threshold'}
              </strong>
              )
            </span>
          )}
        </span>
      </div>
      <div className="relative h-2.5 w-full overflow-visible rounded-full bg-[#EFF2EC]">
        <div className={`h-full rounded-full ${colorClass}`} style={{ width: `${pct}%` }} />
        {thrPct !== null && (
          <div
            title={`Reference threshold: ${threshold?.toFixed(decimals)}`}
            className="absolute -top-0.5 h-3.5 w-0.5 bg-[#16241B]"
            style={{ left: `${thrPct}%` }}
          />
        )}
      </div>
    </div>
  );
};

export const InvestigationDetailView: React.FC<Props> = ({ result, allowPdfDownload = true }) => {
  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const [pdfError, setPdfError] = useState<string | null>(null);
  const [techOpen, setTechOpen] = useState(false);

  const outcome = presentInvestigationOutcome(result);
  const ecoView = presentEcologicalSummary(result.ecological_plausibility, result.assessment);
  const isOverallNoise = result.assessment === 'NOISE';

  const handleDownloadPdf = async () => {
    setPdfError(null);
    setDownloadingPdf(true);
    try {
      await downloadReportPdf(result.observation_id);
    } catch (err) {
      setPdfError(err instanceof Error ? err.message : 'Unable to download PDF report.');
    } finally {
      setDownloadingPdf(false);
    }
  };

  const explanationLines = (result.explanation || '')
    .split('\n')
    .map((s) => s.trim())
    .filter(Boolean);

  const verdictTopBar =
    result.assessment === 'KNOWN'
      ? 'border-t-4 border-t-[#16A36A]'
      : result.assessment === 'AMBIGUOUS'
      ? 'border-t-4 border-t-[#D97706]'
      : result.assessment === 'POTENTIALLY_UNFAMILIAR'
      ? 'border-t-4 border-t-[#7C3AED]'
      : 'border-t-4 border-t-[#64748B]';
  const confPctRing =
    typeof result.confidence === 'number' ? Math.round(Math.max(0, Math.min(1, result.confidence)) * 100) : null;

  return (
    <div className="space-y-4 animate-fade-up">
      {pdfError && <ErrorBanner message={pdfError} onDismiss={() => setPdfError(null)} />}

      {/* Verdict Hero Card */}
      <div className={`rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-xs ${verdictTopBar}`}>
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0 space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <AssessmentBadge assessment={result.assessment} size="md" />
              <PriorityBadge priority={result.investigation_priority} />
              <span className="font-mono-code rounded-full border border-[#DCE2D8] bg-[#F6F7F4] px-2.5 py-0.5 text-[11px] text-[#516256]">
                {result.observation_id}
              </span>
            </div>
            <div>
              <h2 className="font-serif-display text-2xl font-semibold text-[#16241B] break-words">
                {outcome.primaryHeading}
              </h2>
              <p className="mt-0.5 text-sm italic text-[#516256] break-words">{outcome.secondaryHeading}</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {confPctRing !== null && !isOverallNoise && (
              <div className="flex items-center gap-2 rounded-xl border border-[#E5EAE2] bg-[#F8FAF7] px-2.5 py-1.5" title="Calibrated Identification Confidence">
                <svg viewBox="0 0 40 40" className="h-9 w-9 shrink-0">
                  <circle cx="20" cy="20" r="16" fill="none" stroke="#E5EAE2" strokeWidth="4.5" />
                  <circle
                    cx="20"
                    cy="20"
                    r="16"
                    fill="none"
                    stroke={result.assessment === 'KNOWN' ? '#16A36A' : result.assessment === 'POTENTIALLY_UNFAMILIAR' ? '#7C3AED' : '#D97706'}
                    strokeWidth="4.5"
                    strokeDasharray={`${2 * Math.PI * 16 * (confPctRing / 100)} ${2 * Math.PI * 16}`}
                    transform="rotate(-90 20 20)"
                    strokeLinecap="round"
                  />
                  <text x="20" y="23" textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#162D24">
                    {confPctRing}%
                  </text>
                </svg>
                <span className="text-[10px] font-semibold leading-tight text-[#64756C]">
                  Calibrated<br />Score
                </span>
              </div>
            )}
            {result.processing_time_ms !== undefined && (
              <div className="flex items-center gap-1.5 rounded-lg border border-[#DCE2D8] bg-[#F6F7F4] px-3 py-1.5 text-xs text-[#516256]">
                <Clock className="h-3.5 w-3.5 text-[#1B5E3F]" />
                <span className="font-mono-code">{result.processing_time_ms.toFixed(1)} ms</span>
              </div>
            )}
            {allowPdfDownload && (
              <button
                type="button"
                onClick={handleDownloadPdf}
                disabled={downloadingPdf}
                className="inline-flex items-center gap-2 rounded-lg bg-[#1B5E3F] px-3.5 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-[#154A31] disabled:opacity-60"
              >
                <Download className="h-3.5 w-3.5" />
                {downloadingPdf ? 'Generating PDF...' : 'Download PDF Report'}
              </button>
            )}
          </div>
        </div>

        {/* Unfamiliar Closest Reference & Scientific Caution */}
        {result.assessment === 'POTENTIALLY_UNFAMILIAR' && (
          <div className="mt-4 space-y-2.5">
            {outcome.closestReferenceText && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#DDD6FE] bg-[#F5F3FF] px-4 py-2.5 text-xs">
                <div>
                  <span className="font-semibold text-[#5B21B6]">Closest Known Reference: </span>
                  <span className="font-medium text-[#16241B]">{outcome.closestReferenceText}</span>
                </div>
                <div>
                  <span className="text-[#5B21B6]">Closest Reference Confidence: </span>
                  <strong className="font-mono-code text-[#16241B]">{outcome.confidenceText}</strong>
                </div>
              </div>
            )}
            <div className="flex items-start gap-2.5 rounded-xl border border-[#C4B5FD] bg-[#F5F3FF] px-3.5 py-2.5 text-xs text-[#5B21B6]">
              <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
              <span>
                <strong>Scientific Caution:</strong> {outcome.cautionBanner}
              </span>
            </div>
          </div>
        )}

        {/* Ambiguous / Conflicting Multimodal Candidates Side-by-Side */}
        {result.assessment === 'AMBIGUOUS' && (outcome.visualCandidateText || outcome.acousticCandidateText) && (
          <div className="mt-4 space-y-2 rounded-xl border border-[#FCD34D] bg-[#FFFBEB] p-3.5 text-xs">
            {outcome.visualCandidateText && outcome.acousticCandidateText && (
              <p className="font-semibold text-[#92400E]">
                The photograph and recording suggest different species.
              </p>
            )}
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              {outcome.visualCandidateText && (
                <div className="rounded-lg border border-[#FDE68A] bg-white px-3 py-2">
                  <span className="text-[11px] font-medium text-[#92400E]">Visual Candidate</span>
                  <div className="font-semibold text-[#16241B]">{outcome.visualCandidateText}</div>
                </div>
              )}
              {outcome.acousticCandidateText && (
                <div className="rounded-lg border border-[#FDE68A] bg-white px-3 py-2">
                  <span className="text-[11px] font-medium text-[#92400E]">Acoustic Candidate</span>
                  <div className="font-semibold text-[#16241B]">{outcome.acousticCandidateText}</div>
                </div>
              )}
            </div>
            {outcome.closestReferenceText && (
              <div className="text-[11px] text-[#92400E]">
                <strong>Leading Candidate (Pending Verification):</strong> {outcome.closestReferenceText}
              </div>
            )}
          </div>
        )}

        {/* Insufficient Evidence Specific Reasons */}
        {result.assessment === 'INSUFFICIENT_EVIDENCE' && outcome.insufficientReasons.length > 0 && (
          <div className="mt-4 rounded-xl border border-[#BFDBFE] bg-[#EFF6FF] px-3.5 py-2.5 text-xs text-[#1E40AF]">
            <strong>Reason:</strong> {outcome.insufficientReasons.join(' ')}
          </div>
        )}

        {/* Confidence, Margin, Entropy & Agreement */}
        <div className="mt-4 grid grid-cols-2 gap-3 rounded-xl border border-[#E5EAE2] bg-[#FAFBF9] p-3.5 sm:grid-cols-4">
          <div>
            <div className="text-[11px] font-medium text-[#516256]">
              {outcome.confidenceLabel}
              <InfoTooltip label="calibrated confidence" text={METRIC_TOOLTIPS.calibratedConfidence} />
            </div>
            <div className="font-mono-code mt-0.5 text-base font-semibold text-[#1B5E3F]">
              {outcome.confidenceText}
            </div>
          </div>
          <div>
            <div className="text-[11px] font-medium text-[#516256]">
              Top-1 vs Top-2 Margin
              <InfoTooltip label="margin" text={METRIC_TOOLTIPS.margin} />
            </div>
            <div className="font-mono-code mt-0.5 text-base font-semibold text-[#16241B]">
              {outcome.marginApplicable ? result.uncertainty_margin.toFixed(3) : 'Not applicable'}
            </div>
          </div>
          <div>
            <div className="text-[11px] font-medium text-[#516256]">
              Prediction Entropy
              <InfoTooltip label="entropy" text={METRIC_TOOLTIPS.entropy} />
            </div>
            <div className="font-mono-code mt-0.5 text-base font-semibold text-[#16241B]">
              {result.uncertainty_entropy.toFixed(3)}
            </div>
          </div>
          <div>
            <div className="text-[11px] font-medium text-[#516256]">Evidence Agreement</div>
            <div className="mt-1 text-xs font-medium text-[#16241B]">
              {formatAgreementLabel(result.evidence_agreement)}
            </div>
          </div>
        </div>

        {/* Human-Readable Recommended Action & Structured Explanation */}
        <div className="mt-4 space-y-2.5">
          <div className="rounded-xl border border-[#B7DBC8] bg-[#E6F2EC]/70 px-3.5 py-2.5 text-xs text-[#154A31]">
            <span className="font-semibold">Recommended Field Action: </span>
            <span>{outcome.recommendedActionText}</span>
          </div>

          <div className="rounded-xl border border-[#DCE2D8] bg-[#F8F9F6] p-3.5 text-xs leading-relaxed text-[#24352B]">
            <div className="mb-1.5 flex flex-wrap items-center gap-1.5 font-semibold text-[#16241B]">
              <FileText className="h-3.5 w-3.5 text-[#1B5E3F]" />
              <span>Evidence Synthesis</span>
              <span className="rounded-full border border-[#DCE2D8] bg-white px-2 py-0.5 text-[10px] font-medium text-[#1B5E3F] ml-auto">
                {formatExplanationSource(result.explanation_source)}
              </span>
            </div>
            <div className="space-y-1.5">
              {explanationLines.map((ln, idx) => (
                <p key={idx}>{ln}</p>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Multimodal Evidence Cards */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <ModalityPanel
          title="Visual Evidence (EfficientNet-B0)"
          icon={<Camera className="h-4 w-4 text-[#1B5E3F]" />}
          ev={result.image_evidence}
          osDec={result.image_open_set}
          overallNoise={isOverallNoise}
        />
        <ModalityPanel
          title="Acoustic Evidence (MIL Spec-CNN)"
          icon={<Mic className="h-4 w-4 text-[#1B5E3F]" />}
          ev={result.audio_evidence}
          osDec={result.audio_open_set}
          overallNoise={isOverallNoise}
        />
      </div>

      {/* Open-Set Numeric Reference Gauges & Spatial Map */}
      {(result.image_open_set || result.audio_open_set || (result.latitude != null && result.longitude != null)) && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="rounded-xl border border-[#DCE2D8] bg-white p-4 shadow-2xs">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-sm font-semibold text-[#16241B]">
                <Activity className="h-4 w-4 text-[#1B5E3F]" />
                <span>Open-Set Decision Telemetry</span>
              </div>
              <span className="text-[10px] text-[#6B7B70]">Numeric distance &amp; novelty scales</span>
            </div>
            <div className="mt-3 space-y-3 text-xs">
              {[result.image_open_set, result.audio_open_set]
                .filter((d): d is OpenSetDecision => Boolean(d))
                .map((dec) => {
                  const novThr =
                    typeof dec.thresholds_used?.unfam_novelty_min === 'number'
                      ? dec.thresholds_used.unfam_novelty_min
                      : undefined;
                  const distThr =
                    typeof dec.thresholds_used?.unfam_dist_min === 'number'
                      ? dec.thresholds_used.unfam_dist_min
                      : undefined;
                  const novScale = Math.max(1.25, dec.novelty_score * 1.15, (novThr ?? 0.6) * 1.2);
                  const distScale = Math.max(0.8, dec.prototype_cosine_distance * 1.15, (distThr ?? 0.35) * 1.2);

                  return (
                    <div key={dec.modality} className="space-y-2.5 rounded-lg bg-[#FAFBF9] p-3">
                      <div className="flex items-center justify-between font-semibold uppercase text-[#16241B]">
                        <span>{dec.modality} modality</span>
                        <AssessmentBadge assessment={dec.assessment} />
                      </div>
                      <div>
                        <div className="flex justify-between text-[11px] text-[#516256]">
                          <span>
                            Calibrated Confidence
                            <InfoTooltip label="calibrated confidence" text={METRIC_TOOLTIPS.calibratedConfidence} />
                          </span>
                          <span className="font-mono-code">
                            {(dec.calibrated_confidence * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="mt-1 h-2 w-full overflow-hidden rounded-full bg-[#EFF2EC]">
                          <div
                            className="h-full rounded-full bg-[#1B5E3F]"
                            style={{ width: `${Math.min(100, Math.round(dec.calibrated_confidence * 100))}%` }}
                          />
                        </div>
                      </div>
                      <NumericGaugeRow
                        label="Novelty Score (display scale 0–max)"
                        tooltip={METRIC_TOOLTIPS.noveltyScore}
                        value={dec.novelty_score}
                        threshold={novThr}
                        scaleMax={novScale}
                        colorClass="bg-[#7C3AED]"
                        decimals={3}
                      />
                      <NumericGaugeRow
                        label="Prototype Cosine Distance"
                        tooltip={METRIC_TOOLTIPS.cosineDistance}
                        value={dec.prototype_cosine_distance}
                        threshold={distThr}
                        scaleMax={distScale}
                        colorClass="bg-[#D97706]"
                        decimals={4}
                      />
                    </div>
                  );
                })}
            </div>
          </div>

          {result.latitude != null && result.longitude != null && (
            <EcologicalMap
              latitude={String(result.latitude)}
              longitude={String(result.longitude)}
              interactive={false}
            />
          )}
        </div>
      )}

      {/* Ecological Plausibility & Expandable Technical Details */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-[#DCE2D8] bg-white p-4 shadow-2xs">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#16241B]">
              <Globe2 className="h-4 w-4 text-[#1B5E3F]" />
              <span>GBIF Ecological Plausibility</span>
            </div>
            {result.ecological_plausibility && ecoView.showProminently && (
              <span className="font-mono-code rounded-full border border-[#DCE2D8] bg-[#F6F7F4] px-2.5 py-0.5 text-[11px] font-medium text-[#16241B]">
                {result.ecological_plausibility.interpretation}
              </span>
            )}
          </div>
          <p className="mt-2.5 text-xs leading-relaxed text-[#24352B]">{ecoView.headline}</p>
          {result.ecological_plausibility && ecoView.showProminently && (
            <div className="mt-3 space-y-2.5 text-xs">
              <div className="grid grid-cols-2 gap-2 rounded-lg bg-[#F6F7F4] p-2.5">
                <div>
                  <span className="text-[#6B7B70]">Geographic Support:</span>{' '}
                  <strong className="text-[#16241B]">{result.ecological_plausibility.geographic_support}</strong>
                </div>
                <div>
                  <span className="text-[#6B7B70]">Seasonal Support:</span>{' '}
                  <strong className="text-[#16241B]">{ecoView.seasonalText}</strong>
                </div>
                <div>
                  <span className="text-[#6B7B70]">Reference Records:</span>{' '}
                  <strong className="font-mono-code text-[#16241B]">
                    {result.ecological_plausibility.reference_sample_size}
                  </strong>
                </div>
                <div>
                  <span className="text-[#6B7B70]">Elevation / Habitat:</span>{' '}
                  <strong className="text-[#16241B]">
                    {ecoView.elevationText} / {ecoView.habitatText}
                  </strong>
                </div>
              </div>
              {result.ecological_plausibility.limitations.length > 0 && (
                <div className="rounded-lg border border-[#E5EAE2] bg-[#FAFBF9] p-2.5 text-[11px] text-[#516256]">
                  <strong>Caveats:</strong> {result.ecological_plausibility.limitations.slice(0, 2).join(' ')}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Technical Details & Provenance (Expandable) */}
        <div className="rounded-xl border border-[#DCE2D8] bg-white p-4 shadow-2xs">
          <button
            type="button"
            onClick={() => setTechOpen((v) => !v)}
            className="flex w-full items-center justify-between text-left text-sm font-semibold text-[#16241B]"
          >
            <span className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-[#1B5E3F]" />
              <span>Technical Details &amp; Model Provenance</span>
            </span>
            {techOpen ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
          </button>

          <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
            <div>
              <dt className="text-[#6B7B70]">
                Inference Runtime / Device
              </dt>
              <dd className="font-mono-code font-medium text-[#16241B]">
                {String(result.model_and_threshold_provenance.inference_runtime || 'auto')} (
                {String(result.model_and_threshold_provenance.device || 'cpu')})
              </dd>
            </div>
            <div>
              <dt className="text-[#6B7B70]">
                Temp Calibration
                <InfoTooltip label="temperature calibration" text={METRIC_TOOLTIPS.temperatureCalibration} />
              </dt>
              <dd className="font-mono-code font-medium text-[#16241B]">
                Img {String(result.model_and_threshold_provenance.image_temperature ?? '—')} / Aud{' '}
                {String(result.model_and_threshold_provenance.audio_temperature ?? '—')}
              </dd>
            </div>
            <div>
              <dt className="text-[#6B7B70]">Held-Out Species Profiles</dt>
              <dd className="font-medium text-[#1B5E3F]">
                {result.model_and_threshold_provenance.unfamiliar_profiles_blocked ? 'Strictly Blocked' : 'Open'}
              </dd>
            </div>
            <div>
              <dt className="text-[#6B7B70]">Action Code</dt>
              <dd className="font-mono-code truncate text-[11px] text-[#516256]" title={result.recommended_next_action}>
                {result.recommended_next_action}
              </dd>
            </div>
          </dl>

          {techOpen && (
            <div className="mt-3 space-y-2 border-t border-[#EAEEE8] pt-3 text-xs">
              {[result.image_evidence, result.audio_evidence]
                .filter((ev): ev is ModalityPrediction => Boolean(ev))
                .map((ev) => (
                  <div key={ev.modality} className="rounded-lg bg-[#F6F7F4] p-2.5 space-y-1">
                    <div className="font-semibold uppercase text-[#16241B]">{ev.modality} technical telemetry</div>
                    <div className="font-mono-code text-[11px] text-[#516256]">
                      Raw Conf:{' '}
                      {typeof ev.raw_confidence === 'number' ? `${(ev.raw_confidence * 100).toFixed(1)}%` : '—'} |
                      Prototype Similarity
                      <InfoTooltip label="prototype similarity" text={METRIC_TOOLTIPS.prototypeSimilarity} />:{' '}
                      {ev.max_prototype_cosine_similarity?.toFixed(4) ?? '—'}
                    </div>
                    {isOverallNoise && ev.top3_predictions.length > 0 && (
                      <div className="text-[11px] text-[#475569]">
                        Rejected candidates:{' '}
                        {ev.top3_predictions
                          .map((c) => `${c.common_name} (${(c.calibrated_prob * 100).toFixed(1)}%)`)
                          .join(', ')}
                      </div>
                    )}
                    {ev.quality.flags.length > 0 && (
                      <div className="flex flex-wrap gap-1 pt-1">
                        {ev.quality.flags.map((flag) => (
                          <span
                            key={flag}
                            className="font-mono-code rounded bg-[#FEF3C7] px-1.5 py-0.5 text-[10px] text-[#92400E]"
                          >
                            {flag}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              {isOverallNoise && result.ecological_plausibility && (
                <div className="rounded-lg bg-[#F6F7F4] p-2.5 text-[11px] text-[#475569]">
                  Optional reference diagnostics ({result.ecological_plausibility.species_code}):{' '}
                  {result.ecological_plausibility.reference_sample_size} GBIF records.
                </div>
              )}
            </div>
          )}

          {result.warnings.length > 0 && (
            <div className="mt-3 space-y-1">
              {result.warnings.map((w, i) => (
                <div key={i} className="flex items-start gap-1.5 text-[11px] text-[#516256]">
                  <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#1B5E3F]" />
                  <span>{w}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
