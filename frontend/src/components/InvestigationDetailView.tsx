import React, { useState } from 'react';
import {
  Activity,
  Camera,
  Clock,
  Download,
  FileText,
  Globe2,
  Info,
  Mic,
  ShieldAlert,
} from 'lucide-react';
import { downloadReportPdf } from '../lib/api';
import { InvestigationData, ModalityPrediction, OpenSetDecision } from '../types/api';
import { AssessmentBadge, ErrorBanner, PriorityBadge, QualityBadge } from './Badges';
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
}> = ({ title, icon, ev, osDec }) => {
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

  return (
    <div className="rounded-xl border border-[#DCE2D8] bg-white p-4 shadow-2xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-sm font-semibold text-[#16241B]">
          {icon}
          <span>{title}</span>
          {ev.source_path && (
            <span className="font-mono-code max-w-[180px] truncate rounded bg-[#EFF2EC] px-1.5 py-0.5 text-[11px] font-normal text-[#516256]">
              {ev.source_path}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          <QualityBadge severity={ev.quality.severity} />
          {osDec && <AssessmentBadge assessment={osDec.assessment} />}
        </div>
      </div>

      {/* Top 3 species candidates */}
      <div className="mt-3 space-y-2">
        <div className="text-[11px] font-semibold uppercase tracking-wider text-[#516256]">
          Top-3 Calibrated Candidates
        </div>
        {ev.top3_predictions.map((cand, idx) => (
          <div key={cand.species_code} className="space-y-1">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-[#16241B]">
                {idx + 1}. {cand.common_name}{' '}
                <span className="font-mono-code text-[11px] text-[#516256]">({cand.species_code})</span>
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

      {/* Open-set & QA telemetry */}
      <div className="mt-4 grid grid-cols-2 gap-2 rounded-lg bg-[#F6F7F4] p-3 text-xs sm:grid-cols-3">
        <div>
          <span className="text-[#6B7B70]">Cosine Dist</span>
          <div className="font-mono-code font-medium text-[#16241B]">
            {ev.prototype_cosine_distance?.toFixed(4) ?? '—'}
          </div>
        </div>
        <div>
          <span className="text-[#6B7B70]">Novelty Score</span>
          <div className="font-mono-code font-medium text-[#16241B]">
            {osDec ? osDec.novelty_score.toFixed(3) : '—'}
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
              <span className="text-[#6B7B70]">MIL Segments</span>
              <div className="font-mono-code font-medium text-[#16241B]">
                {ev.audio_segment_stats
                  ? `${ev.audio_segment_stats.usable_non_silent_segments}/${ev.audio_segment_stats.total_segments}`
                  : '—'}
              </div>
            </div>
            <div>
              <span className="text-[#6B7B70]">Seg Disagreement</span>
              <div className="font-mono-code font-medium text-[#16241B]">
                {ev.audio_segment_stats
                  ? ev.audio_segment_stats.segment_disagreement_score.toFixed(2)
                  : '—'}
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

      {ev.quality.flags.length > 0 && (
        <div className="mt-2 flex flex-wrap gap-1.5">
          {ev.quality.flags.map((flag) => (
            <span
              key={flag}
              className="font-mono-code rounded bg-[#FEF3C7] px-2 py-0.5 text-[10px] font-medium text-[#92400E]"
            >
              {flag}
            </span>
          ))}
        </div>
      )}

      {osDec && osDec.reasons.length > 0 && (
        <p className="mt-2.5 text-xs leading-relaxed text-[#516256]">{osDec.reasons.join(' ')}</p>
      )}
    </div>
  );
};

export const InvestigationDetailView: React.FC<Props> = ({ result, allowPdfDownload = true }) => {
  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const [pdfError, setPdfError] = useState<string | null>(null);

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

  return (
    <div className="space-y-4">
      {pdfError && <ErrorBanner message={pdfError} onDismiss={() => setPdfError(null)} />}

      {/* Verdict Hero Card */}
      <div className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-xs">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <AssessmentBadge assessment={result.assessment} size="md" />
              <PriorityBadge priority={result.investigation_priority} />
              <span className="font-mono-code rounded-full border border-[#DCE2D8] bg-[#F6F7F4] px-2.5 py-0.5 text-[11px] text-[#516256]">
                {result.observation_id}
              </span>
            </div>
            <div>
              <h2 className="font-serif-display text-2xl font-semibold text-[#16241B]">
                {result.common_name || result.candidate_species || 'Unresolved Wildlife Signal'}
              </h2>
              {result.scientific_name && (
                <p className="text-sm italic text-[#516256]">
                  {result.scientific_name}{' '}
                  {result.candidate_species && (
                    <span className="font-mono-code not-italic text-xs text-[#6B7B70]">
                      [{result.candidate_species}]
                    </span>
                  )}
                </p>
              )}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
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

        {/* Scientific Non-Discovery Guardrail Banner */}
        {result.assessment === 'POTENTIALLY_UNFAMILIAR' && (
          <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-[#F9A8D4] bg-[#FDF2F8] px-3.5 py-2.5 text-xs text-[#9D174D]">
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
            <span>
              <strong>Scientific Caution:</strong> Flagging an observation as POTENTIALLY_UNFAMILIAR indicates novelty
              relative to the 10 known baseline bird classes. ECHOES never automatically claims discovery of a new
              species; human bioacoustic/taxonomic review is required.
            </span>
          </div>
        )}

        {/* Confidence, Margin, Entropy & Agreement */}
        <div className="mt-4 grid grid-cols-2 gap-3 rounded-xl border border-[#E5EAE2] bg-[#FAFBF9] p-3.5 sm:grid-cols-4">
          <div>
            <div className="text-[11px] font-medium text-[#516256]">Calibrated Confidence</div>
            <div className="font-mono-code mt-0.5 text-lg font-semibold text-[#1B5E3F]">
              {(result.confidence * 100).toFixed(1)}%
            </div>
          </div>
          <div>
            <div className="text-[11px] font-medium text-[#516256]">Top-1 vs Top-2 Margin</div>
            <div className="font-mono-code mt-0.5 text-lg font-semibold text-[#16241B]">
              {result.uncertainty_margin.toFixed(3)}
            </div>
          </div>
          <div>
            <div className="text-[11px] font-medium text-[#516256]">Prediction Entropy</div>
            <div className="font-mono-code mt-0.5 text-lg font-semibold text-[#16241B]">
              {result.uncertainty_entropy.toFixed(3)}
            </div>
          </div>
          <div>
            <div className="text-[11px] font-medium text-[#516256]">Evidence Agreement</div>
            <div className="font-mono-code mt-1 truncate text-xs font-medium text-[#16241B]" title={result.evidence_agreement}>
              {result.evidence_agreement}
            </div>
          </div>
        </div>

        {/* Recommended Action & Explanation */}
        <div className="mt-4 space-y-2.5">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="font-semibold text-[#516256]">Recommended Action:</span>
            <span className="font-mono-code rounded-md bg-[#E6F2EC] px-2.5 py-0.5 font-medium text-[#1B5E3F]">
              {result.recommended_next_action}
            </span>
          </div>
          <div className="rounded-xl border border-[#DCE2D8] bg-[#F8F9F6] p-3.5 text-xs leading-relaxed text-[#24352B]">
            <div className="mb-1 flex items-center gap-1.5 font-semibold text-[#16241B]">
              <FileText className="h-3.5 w-3.5 text-[#1B5E3F]" />
              <span>Evidence Synthesis</span>
              <span className="font-mono-code ml-auto text-[10px] font-normal text-[#6B7B70]">
                {result.explanation_source}
              </span>
            </div>
            {result.explanation}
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
        />
        <ModalityPanel
          title="Acoustic Evidence (MIL Spec-CNN)"
          icon={<Mic className="h-4 w-4 text-[#1B5E3F]" />}
          ev={result.audio_evidence}
          osDec={result.audio_open_set}
        />
      </div>

      {/* Visualisation: Confidence vs Novelty Telemetry & Spatial Pin */}
      {(result.image_open_set || result.audio_open_set || (result.latitude != null && result.longitude != null)) && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="rounded-xl border border-[#DCE2D8] bg-white p-4 shadow-2xs">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#16241B]">
              <Activity className="h-4 w-4 text-[#1B5E3F]" />
              <span>Open-Set Decision Profile Visualisation</span>
            </div>
            <div className="mt-3 space-y-3 text-xs">
              {[result.image_open_set, result.audio_open_set]
                .filter((d): d is OpenSetDecision => Boolean(d))
                .map((dec) => (
                  <div key={dec.modality} className="space-y-1.5 rounded-lg bg-[#FAFBF9] p-3">
                    <div className="flex items-center justify-between font-semibold uppercase text-[#16241B]">
                      <span>{dec.modality} modality</span>
                      <span className="font-mono-code text-[#1B5E3F]">
                        Novelty {dec.novelty_score.toFixed(3)}
                      </span>
                    </div>
                    <div className="space-y-1">
                      <div className="flex justify-between text-[11px] text-[#516256]">
                        <span>Calibrated Confidence</span>
                        <span className="font-mono-code">{(dec.calibrated_confidence * 100).toFixed(1)}%</span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-[#EFF2EC]">
                        <div
                          className="h-full rounded-full bg-[#1B5E3F]"
                          style={{ width: `${Math.min(100, Math.round(dec.calibrated_confidence * 100))}%` }}
                        />
                      </div>
                      <div className="flex justify-between text-[11px] text-[#516256]">
                        <span>Novelty Deviation</span>
                        <span className="font-mono-code">{(dec.novelty_score * 100).toFixed(1)}%</span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-[#EFF2EC]">
                        <div
                          className="h-full rounded-full bg-[#BE185D]"
                          style={{ width: `${Math.min(100, Math.round(dec.novelty_score * 100))}%` }}
                        />
                      </div>
                      <div className="flex justify-between text-[11px] text-[#516256]">
                        <span>Prototype Cosine Distance</span>
                        <span className="font-mono-code">{dec.prototype_cosine_distance.toFixed(4)}</span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-[#EFF2EC]">
                        <div
                          className="h-full rounded-full bg-[#D97706]"
                          style={{ width: `${Math.min(100, Math.round(dec.prototype_cosine_distance * 100))}%` }}
                        />
                      </div>
                    </div>
                  </div>
                ))}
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

      {/* Ecological Plausibility & Provenance */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-[#DCE2D8] bg-white p-4 shadow-2xs">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#16241B]">
              <Globe2 className="h-4 w-4 text-[#1B5E3F]" />
              <span>GBIF Ecological Plausibility</span>
            </div>
            {result.ecological_plausibility && (
              <span className="font-mono-code rounded-full border border-[#DCE2D8] bg-[#F6F7F4] px-2.5 py-0.5 text-[11px] font-medium text-[#16241B]">
                {result.ecological_plausibility.interpretation}
              </span>
            )}
          </div>
          {result.ecological_plausibility ? (
            <div className="mt-3 space-y-2.5 text-xs">
              <div className="grid grid-cols-2 gap-2 rounded-lg bg-[#F6F7F4] p-2.5">
                <div>
                  <span className="text-[#6B7B70]">Geographic Support:</span>{' '}
                  <strong className="text-[#16241B]">{result.ecological_plausibility.geographic_support}</strong>
                </div>
                <div>
                  <span className="text-[#6B7B70]">Seasonal Support:</span>{' '}
                  <strong className="text-[#16241B]">{result.ecological_plausibility.seasonal_support}</strong>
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
                    {result.ecological_plausibility.elevation_compatibility} /{' '}
                    {result.ecological_plausibility.habitat_support}
                  </strong>
                </div>
              </div>
              {result.ecological_plausibility.supporting_evidence.length > 0 && (
                <ul className="list-disc space-y-1 pl-4 text-[#24352B]">
                  {result.ecological_plausibility.supporting_evidence.map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              )}
              {result.ecological_plausibility.limitations.length > 0 && (
                <div className="rounded-lg border border-[#E5EAE2] bg-[#FAFBF9] p-2.5 text-[11px] text-[#516256]">
                  <strong>Caveats:</strong> {result.ecological_plausibility.limitations.slice(0, 2).join(' ')}
                </div>
              )}
            </div>
          ) : (
            <p className="mt-2 text-xs text-[#6B7B70]">
              Ecological lookup omitted (no candidate species or non-biological/insufficient signal). Missing reference
              coverage is never treated as species absence.
            </p>
          )}
        </div>

        <div className="rounded-xl border border-[#DCE2D8] bg-white p-4 shadow-2xs">
          <div className="flex items-center gap-2 text-sm font-semibold text-[#16241B]">
            <Activity className="h-4 w-4 text-[#1B5E3F]" />
            <span>Model & Threshold Provenance</span>
          </div>
          <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
            <div>
              <dt className="text-[#6B7B70]">Inference Device</dt>
              <dd className="font-mono-code font-medium text-[#16241B]">
                {String(result.model_and_threshold_provenance.device || 'auto')}
              </dd>
            </div>
            <div>
              <dt className="text-[#6B7B70]">Calibration Temps (Img / Aud)</dt>
              <dd className="font-mono-code font-medium text-[#16241B]">
                {String(result.model_and_threshold_provenance.image_temperature ?? '—')} /{' '}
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
              <dt className="text-[#6B7B70]">Adaption AI Connected</dt>
              <dd className="font-mono-code font-medium text-[#16241B]">
                {String(Boolean(result.model_and_threshold_provenance.adaption_ai_connected))}
              </dd>
            </div>
          </dl>
          {result.warnings.length > 0 && (
            <div className="mt-3 space-y-1">
              {result.warnings.map((w, i) => (
                <div key={i} className="flex items-center gap-1.5 text-[11px] text-[#516256]">
                  <Info className="h-3.5 w-3.5 shrink-0 text-[#1B5E3F]" />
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
