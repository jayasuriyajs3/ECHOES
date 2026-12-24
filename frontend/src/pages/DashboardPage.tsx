import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Clock,
  CopyCheck,
  FileAudio,
  Layers,
  RefreshCw,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import {
  fetchAlerts,
  fetchAssessmentDistribution,
  fetchDashboardSummary,
  fetchSpeciesDistributionBundle,
  fetchTimeline,
} from '../lib/api';
import {
  AlertItem,
  AssessmentDistributionItem,
  DashboardSummaryData,
  PriorityDistributionItem,
  SpeciesDistributionItem,
  TimelineItem,
} from '../types/api';
import {
  InteractiveAssessmentDonut,
  InteractivePriorityChart,
  InteractiveSpeciesChart,
  InteractiveTimelineChart,
} from '../components/AnalyticsCharts';
import {
  EmptyStateCard,
  ErrorBanner,
  LoadingCard,
  PriorityBadge,
} from '../components/Badges';

interface Props {
  onGoToInvestigate: () => void;
  refreshToken: number;
}

export const DashboardPage: React.FC<Props> = ({ onGoToInvestigate, refreshToken }) => {
  const [summary, setSummary] = useState<DashboardSummaryData | null>(null);
  const [speciesDist, setSpeciesDist] = useState<SpeciesDistributionItem[]>([]);
  const [unfamiliarRefs, setUnfamiliarRefs] = useState<SpeciesDistributionItem[]>([]);
  const [priorityDist, setPriorityDist] = useState<PriorityDistributionItem[]>([]);
  const [assessDist, setAssessDist] = useState<AssessmentDistributionItem[]>([]);
  const [timeline, setTimeline] = useState<TimelineItem[]>([]);
  const [alerts, setAlerts] = useState<AlertItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [sumData, spBundle, asData, tlData, alData] = await Promise.all([
        fetchDashboardSummary(),
        fetchSpeciesDistributionBundle(),
        fetchAssessmentDistribution(),
        fetchTimeline(),
        fetchAlerts(),
      ]);
      setSummary(sumData);
      setSpeciesDist(spBundle.species);
      setUnfamiliarRefs(spBundle.unfamiliar_references);
      setPriorityDist(spBundle.priority_distribution);
      setAssessDist(asData);
      setTimeline(tlData);
      setAlerts(alData.alerts);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load dashboard analytics.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll, refreshToken]);

  if (loading && !summary) {
    return <LoadingCard label="Aggregating session biodiversity telemetry..." />;
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="font-serif-display text-2xl font-semibold text-[#16241B] sm:text-3xl">
            Session Observatory Analytics
          </h1>
          <p className="mt-1 text-sm text-[#516256]">
            Live PostgreSQL session metrics scoped strictly to your current investigation session. Zero fabricated counts.
          </p>
        </div>
        <button
          type="button"
          onClick={loadAll}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-lg border border-[#DCE2D8] bg-white px-3.5 py-2 text-xs font-medium text-[#16241B] shadow-2xs hover:bg-[#EFF2EC]"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh Analytics
        </button>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {summary && (summary.total_investigations ?? summary.total_observations) === 0 ? (
        <EmptyStateCard
          title="No Observations Recorded in This Session"
          description="Your session database starts cleanly empty. Upload a wildlife photo or field recording on the Investigate tab to populate real model telemetry and charts."
          actionLabel="Start First Investigation"
          onAction={onGoToInvestigate}
        />
      ) : (
        summary && (
          <>
            {/* Separated Scientific KPI Grid */}
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
              <div className="rounded-xl border border-[#DCE2D8] bg-white p-4 shadow-2xs">
                <div className="flex items-center justify-between text-xs text-[#516256]">
                  <span>Independent Evidence</span>
                  <Activity className="h-4 w-4 text-[#1B5E3F]" />
                </div>
                <div className="font-mono-code mt-2 text-2xl font-bold text-[#16241B]">
                  {summary.independent_evidence_records ?? summary.total_observations}
                </div>
                <div className="mt-1 text-[10px] text-[#6B7B70]">
                  Total runs: {summary.total_investigations ?? summary.total_observations}
                </div>
              </div>

              <div className="rounded-xl border border-[#DCE2D8] bg-white p-4 shadow-2xs">
                <div className="flex items-center justify-between text-xs text-[#516256]">
                  <span>Known Species</span>
                  <CheckCircle2 className="h-4 w-4 text-[#166534]" />
                </div>
                <div className="font-mono-code mt-2 text-2xl font-bold text-[#166534]">
                  {summary.known_observations}
                </div>
                <div className="mt-1 text-[10px] text-[#6B7B70]">
                  Unique species: {summary.unique_known_species_count ?? speciesDist.length}
                </div>
              </div>

              <div className="rounded-xl border border-[#C4B5FD] bg-[#F5F3FF]/50 p-4 shadow-2xs">
                <div className="flex items-center justify-between text-xs text-[#5B21B6]">
                  <span>Potentially Unfamiliar</span>
                  <ShieldAlert className="h-4 w-4 text-[#6D28D9]" />
                </div>
                <div className="font-mono-code mt-2 text-2xl font-bold text-[#5B21B6]">
                  {summary.potentially_unfamiliar_observations}
                </div>
                <div className="mt-1 text-[10px] text-[#6D28D9]">
                  Clusters: {summary.unfamiliar_clusters_count}
                </div>
              </div>

              <div className="rounded-xl border border-[#DCE2D8] bg-white p-4 shadow-2xs">
                <div className="flex items-center justify-between text-xs text-[#516256]">
                  <span>Ambiguous / Conflict</span>
                  <BarChart3 className="h-4 w-4 text-[#92400E]" />
                </div>
                <div className="font-mono-code mt-2 text-2xl font-bold text-[#92400E]">
                  {summary.ambiguous_observations}
                </div>
                <div className="mt-1 text-[10px] text-[#6B7B70]">
                  High/Crit Priority: {summary.high_priority_investigations}
                </div>
              </div>

              <div className="rounded-xl border border-[#DCE2D8] bg-white p-4 shadow-2xs">
                <div className="flex items-center justify-between text-xs text-[#516256]">
                  <span>Noise / Insufficient</span>
                  <AlertTriangle className="h-4 w-4 text-[#475569]" />
                </div>
                <div className="font-mono-code mt-2 text-2xl font-bold text-[#334155]">
                  {summary.noise_observations} / {summary.insufficient_evidence_observations}
                </div>
                <div className="mt-1 text-[10px] text-[#6B7B70]">Excluded from species counts</div>
              </div>

              <div className="rounded-xl border border-[#DCE2D8] bg-white p-4 shadow-2xs">
                <div className="flex items-center justify-between text-xs text-[#516256]">
                  <span>Duplicates / Files</span>
                  <CopyCheck className="h-4 w-4 text-[#1B5E3F]" />
                </div>
                <div className="font-mono-code mt-2 text-2xl font-bold text-[#16241B]">
                  {summary.duplicate_submissions ?? 0}{' '}
                  <span className="text-xs font-normal text-[#6B7B70]">
                    / {summary.uploaded_files_count ?? 0} files
                  </span>
                </div>
                <div className="mt-1 inline-flex items-center gap-1 text-[10px] text-[#6B7B70]">
                  <Clock className="h-2.5 w-2.5" /> Avg {summary.average_inference_time_ms.toFixed(0)} ms
                </div>
              </div>
            </div>

            {/* 4 Distinct Scientific Charts */}
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              {/* 1. Known Species Distribution */}
              <div className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-2xs">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="text-sm font-semibold text-[#16241B]">Known Species Distribution</h2>
                  <span className="rounded-full bg-[#DCFCE7] px-2 py-0.5 text-[10px] font-semibold text-[#166534]">
                    KNOWN Only
                  </span>
                </div>
                <p className="mb-3 text-xs text-[#6B7B70]">
                  Counts strictly independent KNOWN assessments; ambiguous, unfamiliar, noise, and duplicate submissions
                  are excluded.
                </p>
                <InteractiveSpeciesChart species={speciesDist} />
              </div>

              {/* 2. Investigation Outcomes */}
              <div className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-2xs">
                <h2 className="text-sm font-semibold text-[#16241B]">Investigation Outcomes &amp; Evidence Mix</h2>
                <div className="mt-4">
                  <InteractiveAssessmentDonut
                    items={assessDist}
                    total={summary.independent_evidence_records ?? summary.total_observations}
                  />
                </div>

                <div className="mt-5 border-t border-[#EDF1EA] pt-4">
                  <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-[#16241B]">
                    <Layers className="h-3.5 w-3.5 text-[#1B5E3F]" />
                    <span>Independent Modality Usage</span>
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-center text-xs">
                    <div className="rounded-lg bg-[#F6F7F4] p-2.5">
                      <div className="text-[#6B7B70]">Image-Only</div>
                      <div className="font-mono-code mt-0.5 text-base font-semibold text-[#16241B]">
                        {summary.modality_usage.image_only}
                      </div>
                    </div>
                    <div className="rounded-lg bg-[#F6F7F4] p-2.5">
                      <div className="text-[#6B7B70]">Audio-Only</div>
                      <div className="font-mono-code mt-0.5 text-base font-semibold text-[#16241B]">
                        {summary.modality_usage.audio_only}
                      </div>
                    </div>
                    <div className="rounded-lg bg-[#F6F7F4] p-2.5">
                      <div className="text-[#6B7B70]">Multimodal</div>
                      <div className="font-mono-code mt-0.5 text-base font-semibold text-[#16241B]">
                        {summary.modality_usage.multimodal}
                      </div>
                    </div>
                  </div>
                  <p className="mt-2.5 flex items-center gap-1.5 text-xs text-[#516256]">
                    <FileAudio className="h-3.5 w-3.5 text-[#1B5E3F]" />
                    Recurring Unfamiliar Clusters:{' '}
                    <strong className="font-mono-code">{summary.recurring_unfamiliar_clusters_count}</strong> /{' '}
                    <strong className="font-mono-code">{summary.unfamiliar_clusters_count}</strong> total
                  </p>
                </div>
              </div>

              {/* 3. Unfamiliar Evidence Closest References */}
              <div className="rounded-2xl border border-[#C4B5FD] bg-white p-5 shadow-2xs">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="flex items-center gap-1.5 text-sm font-semibold text-[#16241B]">
                    <Sparkles className="h-4 w-4 text-[#6D28D9]" />
                    <span>Unfamiliar Evidence (Closest Known Reference)</span>
                  </h2>
                  <span className="rounded-full bg-[#F5F3FF] px-2 py-0.5 text-[10px] font-semibold text-[#5B21B6]">
                    Unverified Taxa
                  </span>
                </div>
                <p className="mb-3 text-xs text-[#6B7B70]">
                  Shows which known species an unfamiliar detection resembled most closely — not confirmed identities.
                </p>
                <InteractiveSpeciesChart
                  species={unfamiliarRefs}
                  emptyMessage="No potentially unfamiliar observations in this session."
                  barColor="#6D28D9"
                  nounLabel="unfamiliar obs"
                />
              </div>

              {/* 4. Investigation Priorities */}
              <div className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-2xs">
                <h2 className="text-sm font-semibold text-[#16241B]">Investigation Priorities</h2>
                <p className="mb-3 text-xs text-[#6B7B70]">
                  Triage workload across independent observations by recommended review urgency.
                </p>
                <InteractivePriorityChart
                  items={priorityDist}
                  total={summary.independent_evidence_records ?? summary.total_observations}
                />
              </div>
            </div>

            {/* Daily Timeline & Alerts */}
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <div className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-2xs">
                <h2 className="mb-3 text-sm font-semibold text-[#16241B]">Daily Observation Timeline</h2>
                <InteractiveTimelineChart timeline={timeline} />
              </div>

              <div className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-2xs">
                <h2 className="text-sm font-semibold text-[#16241B]">Recent Session Alerts ({alerts.length})</h2>
                {alerts.length === 0 ? (
                  <p className="mt-4 text-xs text-[#6B7B70]">No HIGH or CRITICAL alerts triggered in this session.</p>
                ) : (
                  <div className="mt-3 space-y-2.5">
                    {alerts.slice(0, 4).map((al) => (
                      <div key={al.alert_id} className="rounded-xl border border-[#E5EAE2] bg-[#FAFBF9] p-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <PriorityBadge priority={al.priority} />
                          <span className="font-mono-code text-[11px] text-[#6B7B70]">{al.observation_id}</span>
                        </div>
                        <p className="mt-1.5 text-xs font-semibold text-[#16241B]">{al.title}</p>
                        <p className="mt-0.5 line-clamp-2 text-[11px] text-[#516256]">{al.message}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </>
        )
      )}
    </div>
  );
};
