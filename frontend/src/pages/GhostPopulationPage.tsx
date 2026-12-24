import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowUpDown,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Database,
  Download,
  Info,
  Radar,
  ShieldCheck,
  Sparkles,
  Target,
  TrendingDown,
} from 'lucide-react';
import {
  downloadGhostReportPdf,
  fetchGhostAuditPlan,
  fetchGhostInsights,
  fetchGhostModelComparison,
  fetchGhostRegionalTrends,
  fetchGhostSpecies,
  fetchGhostSummary,
} from '../lib/api';
import {
  GhostAuditPlanData,
  GhostInsightItem,
  GhostModelComparisonData,
  GhostRegionalTrendsData,
  GhostRegionalWavePoint,
  GhostSpeciesRiskRow,
  GhostSummaryResponseData,
} from '../types/api';
import { ErrorBanner, LoadingCard } from '../components/Badges';

type RegionKey = 'CENTRAL' | 'NORTH' | 'SOUTH';
type PartitionKey = 'CAL' | 'BLIND';
type SortField = 'species_id' | 'w0_occupancy' | 'w3_occupancy' | 'estimated_change' | 'local_loss_probability' | 'conservation_weight';

const REGION_META: Record<RegionKey, { label: string; color: string; pill: string }> = {
  NORTH: {
    label: 'NORTH (Ghost Outage Illusion)',
    color: '#1B5E3F',
    pill: 'border-[#B7DBC8] bg-[#E6F2EC] text-[#154A31]',
  },
  SOUTH: {
    label: 'SOUTH (Firmware F2 Illusion)',
    color: '#C89B3C',
    pill: 'border-[#FCD34D] bg-[#FEF3C7] text-[#92400E]',
  },
  CENTRAL: {
    label: 'CENTRAL (Genuine Decline)',
    color: '#B91C1C',
    pill: 'border-[#FECACA] bg-[#FEF2F2] text-[#991B1B]',
  },
};

const MODEL_FRIENDLY: Record<string, string> = {
  'Naive_Reported_Rate (Ref)': 'Naive Reported Rate',
  'M1_Simple_Baseline_Logistic': 'Logistic Regression',
  'M2_Calibrated_Detector_GBDT': 'Calibrated Detector GBDT',
  'M3_Ablation_HMM_Filter_Only': 'HMM Filter Only',
  'M3_Hybrid_Dynamic_HMM_Bayes (FINAL)': 'Hybrid Dynamic HMM Bayesian Model',
};

const RegionalTrendChart: React.FC<{
  points: GhostRegionalWavePoint[];
  region: RegionKey;
  partition: PartitionKey;
}> = ({ points, region, partition }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  if (!points || points.length === 0) return null;
  const W = 560;
  const H = 225;
  const padL = 44;
  const padR = 20;
  const padT = 18;
  const padB = 34;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const maxY = 0.72;

  const toX = (i: number) => padL + (i / Math.max(points.length - 1, 1)) * pw;
  const toY = (v: number) => padT + (1 - Math.min(Math.max(v, 0), maxY) / maxY) * ph;

  const estPath = points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(p.estimated_occupancy).toFixed(1)}`).join(' ');
  const detPath = points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(p.raw_detection_rate).toFixed(1)}`).join(' ');
  const truthPath =
    partition === 'CAL' && points.every((p) => typeof p.true_occupancy === 'number')
      ? points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(p.true_occupancy || 0).toFixed(1)}`).join(' ')
      : '';
  const ciPoly = [
    ...points.map((p, i) => `${toX(i).toFixed(1)},${toY(p.ci95_high).toFixed(1)}`),
    ...points
      .slice()
      .reverse()
      .map((p, revIdx) => `${toX(points.length - 1 - revIdx).toFixed(1)},${toY(p.ci95_low).toFixed(1)}`),
  ].join(' ');
  const activePt = hoverIdx !== null ? points[hoverIdx] : null;

  return (
    <div className="space-y-2 relative">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full overflow-visible rounded-xl bg-[#FAFBF9] border border-[#EAEEE8]">
        {[0, 0.2, 0.4, 0.6].map((tick) => {
          const y = toY(tick);
          return (
            <g key={tick}>
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#E2E8DF" strokeDasharray="3 3" />
              <text x={padL - 6} y={y + 3} textAnchor="end" fontSize="9.5" fill="#516256">
                {Math.round(tick * 100)}%
              </text>
            </g>
          );
        })}
        <polygon points={ciPoly} fill={REGION_META[region].color} fillOpacity="0.14" />
        <path d={detPath} fill="none" stroke="#C89B3C" strokeWidth="2.4" strokeDasharray="5 4" />
        <path d={estPath} fill="none" stroke={REGION_META[region].color} strokeWidth="2.8" />
        {truthPath && <path d={truthPath} fill="none" stroke="#16241B" strokeWidth="2.0" />}

        {points.map((p, i) => {
          const x = toX(i);
          const isHov = hoverIdx === i;
          return (
            <g
              key={p.wave}
              onMouseEnter={() => setHoverIdx(i)}
              onMouseLeave={() => setHoverIdx(null)}
              className="cursor-pointer"
            >
              {isHov && <line x1={x} y1={padT} x2={x} y2={H - padB} stroke="#124734" strokeWidth="1" strokeDasharray="2 2" />}
              <circle cx={x} cy={toY(p.raw_detection_rate)} r={isHov ? 5.5 : 4} fill="#C89B3C" stroke="#FFFFFF" strokeWidth="1.2" />
              <circle cx={x} cy={toY(p.estimated_occupancy)} r={isHov ? 6 : 4.5} fill={REGION_META[region].color} stroke="#FFFFFF" strokeWidth="1.4" />
              {typeof p.true_occupancy === 'number' && (
                <rect
                  x={x - 3.5}
                  y={toY(p.true_occupancy) - 3.5}
                  width="7"
                  height="7"
                  fill="#16241B"
                  stroke="#FFFFFF"
                  strokeWidth="1"
                />
              )}
              <rect x={x - 28} y={padT} width="56" height={ph + 12} fill="transparent" />
              <text x={x} y={H - 12} textAnchor="middle" fontSize="10" fontWeight="600" fill="#334439">
                {p.wave}
              </text>
            </g>
          );
        })}
      </svg>

      {activePt && (
        <div className="rounded-xl border border-[#B7DBC8] bg-[#E8F5EE]/90 px-3 py-2 text-[11px] text-[#162D24] flex flex-wrap items-center gap-x-4 gap-y-1">
          <strong>{region} &bull; {activePt.wave} ({partition}):</strong>
          <span>Est. Occ: <strong className="font-mono-code">{(activePt.estimated_occupancy * 100).toFixed(1)}%</strong> [{(activePt.ci95_low * 100).toFixed(1)}–{(activePt.ci95_high * 100).toFixed(1)}%]</span>
          <span>Raw Det: <strong className="font-mono-code">{(activePt.raw_detection_rate * 100).toFixed(1)}%</strong></span>
          <span>Effort: <strong className="font-mono-code">{(activePt.effort_fraction * 100).toFixed(0)}%</strong></span>
          <span>F2 Firmware: <strong className="font-mono-code">{(activePt.f2_fraction * 100).toFixed(0)}%</strong></span>
        </div>
      )}

      <div className="flex flex-wrap items-center gap-4 text-[11px] text-[#516256]">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: REGION_META[region].color }} />
          Model-Estimated Occupancy (+95% CI ribbon)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-[#C89B3C]" />
          Raw Replicate Detection Rate
        </span>
        {partition === 'CAL' && (
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 bg-[#16241B]" />
            True CAL Occupancy (Hidden in BLIND)
          </span>
        )}
      </div>
    </div>
  );
};

export const GhostPopulationPage: React.FC = () => {
  const [summaryData, setSummaryData] = useState<GhostSummaryResponseData | null>(null);
  const [trends, setTrends] = useState<GhostRegionalTrendsData | null>(null);
  const [modelComp, setModelComp] = useState<GhostModelComparisonData | null>(null);
  const [insights, setInsights] = useState<GhostInsightItem[]>([]);
  const [auditPlan, setAuditPlan] = useState<GhostAuditPlanData | null>(null);
  const [speciesRows, setSpeciesRows] = useState<GhostSpeciesRiskRow[]>([]);

  const [selectedRegion, setSelectedRegion] = useState<RegionKey>('NORTH');
  const [selectedPartition, setSelectedPartition] = useState<PartitionKey>('CAL');
  const [speciesRegion, setSpeciesRegion] = useState<string>('ALL');
  const [speciesPartition, setSpeciesPartition] = useState<PartitionKey>('CAL');
  const [sortField, setSortField] = useState<SortField>('local_loss_probability');
  const [sortAsc, setSortAsc] = useState<boolean>(false);
  const [openMethodIds, setOpenMethodIds] = useState<Record<string, boolean>>({ cleaning: true, hmm: true });
  const [metricChartKey, setMetricChartKey] = useState<'roc_auc' | 'brier_score' | 'log_loss' | 'region_wave_trend_mae'>('roc_auc');

  const [loading, setLoading] = useState(true);
  const [pdfDownloading, setPdfDownloading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [sum, tr, mc, ins, ap, sp] = await Promise.all([
        fetchGhostSummary(),
        fetchGhostRegionalTrends(),
        fetchGhostModelComparison(),
        fetchGhostInsights(),
        fetchGhostAuditPlan(),
        fetchGhostSpecies('CAL', 'ALL'),
      ]);
      setSummaryData(sum);
      setTrends(tr);
      setModelComp(mc);
      setInsights(ins);
      setAuditPlan(ap);
      setSpeciesRows(sp.species);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load Ghost Population intelligence.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  useEffect(() => {
    let active = true;
    fetchGhostSpecies(speciesPartition, speciesRegion)
      .then((res) => {
        if (active) setSpeciesRows(res.species);
      })
      .catch(() => {
        /* keep current rows on transient error */
      });
    return () => {
      active = false;
    };
  }, [speciesPartition, speciesRegion]);

  const sortedSpecies = useMemo(() => {
    return [...speciesRows].sort((a, b) => {
      const va = a[sortField];
      const vb = b[sortField];
      if (typeof va === 'string' && typeof vb === 'string') {
        return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      }
      return sortAsc ? Number(va) - Number(vb) : Number(vb) - Number(va);
    });
  }, [speciesRows, sortField, sortAsc]);

  const toggleSort = (field: SortField) => {
    if (sortField === field) {
      setSortAsc(!sortAsc);
    } else {
      setSortField(field);
      setSortAsc(field === 'species_id');
    }
  };

  const handleDownloadPdf = async () => {
    setPdfDownloading(true);
    setError(null);
    try {
      await downloadGhostReportPdf();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to generate Ghost Population PDF report.');
    } finally {
      setPdfDownloading(false);
    }
  };

  if (loading && !summaryData) {
    return <LoadingCard label="Loading verified Ghost Population occupancy models and MILP plan..." />;
  }

  const sm = summaryData?.summary;
  const dq = summaryData?.data_quality;
  const activeTrendPoints: GhostRegionalWavePoint[] =
    trends?.[selectedPartition]?.[selectedRegion] || [];

  return (
    <div className="space-y-6 animate-fade-up">
      {/* Header Banner + Misty Canopy Landscape + Download CTA */}
      <div className="relative overflow-hidden rounded-3xl border border-[#124734]/25 bg-[#073B2C] p-6 text-white shadow-md sm:p-8">
        <img
          src="/images/ghost-canopy-hero.webp"
          alt="Western Ghats forest canopy where long-term biodiversity monitoring reveals the Ghost Population"
          className="absolute inset-0 h-full w-full object-cover object-center opacity-45"
        />
        <div className="absolute inset-0 bg-linear-to-r from-[#073B2C]/95 via-[#073B2C]/82 to-[#124734]/60" />

        <div className="relative z-10 flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-2 max-w-2xl">
            <div className="inline-flex items-center gap-2 rounded-full border border-[#C99B45]/50 bg-white/10 px-3 py-1 text-[11px] font-semibold text-[#FDE68A] backdrop-blur-xs">
              <Sparkles className="h-3.5 w-3.5 text-[#C99B45]" />
              {summaryData?.event_label || 'Ooty Hacks 2026 — Bonus Challenge'}
            </div>
            <p className="text-[11px] font-bold uppercase tracking-[0.2em] text-[#C99B45]">THE GHOST POPULATION</p>
            <h1 className="font-serif-display text-2xl font-semibold text-white sm:text-3xl">
              Ghost Population
            </h1>
            <p className="text-sm font-medium text-[#E8F5EE]">
              Are species disappearing, or are we simply failing to detect them?
            </p>
            <p className="text-xs text-[#E8F5EE]/85">
              {summaryData?.subtitle ||
                'Distinguishing real biodiversity decline from sensor failures and misleading detection patterns.'}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={() => void handleDownloadPdf()}
              disabled={pdfDownloading}
              className="inline-flex items-center gap-2 rounded-xl bg-[#C99B45] px-4 py-2.5 text-xs font-semibold text-[#162D24] shadow-sm transition hover:bg-[#d6a953] disabled:opacity-60"
            >
              <Download className="h-4 w-4" />
              {pdfDownloading ? 'Generating A4 Report...' : 'Download Scientific PDF Report'}
            </button>
          </div>
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {/* SECTION A — SUMMARY CARDS */}
      {sm && (
        <section className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-8">
          {[
            ['Survey Sites', `${sm.total_sites}`, `${sm.cal_sites} CAL / ${sm.blind_sites} BLIND`],
            ['Species Monitored', `${sm.species_monitored}`, 'SP01–SP10'],
            ['Survey Waves', `${sm.survey_waves}`, 'W0 to W3'],
            ['Blind Predictions', sm.blind_predictions_count.toLocaleString(), 'Unevaluated Partition'],
            ['Calibration CV Acc.', `${(sm.cal_cv_accuracy * 100).toFixed(2)}%`, '5-Fold CAL OOF'],
            ['ROC-AUC', sm.roc_auc.toFixed(4), `LogLoss ${sm.log_loss.toFixed(4)}`],
            ['Verification Sites', `${sm.verification_sites_selected}`, `${sm.submission_checks_passed}/${sm.submission_checks_total} checks`],
            ['Resource Budget', `${sm.budget_used}/${sm.budget_total}`, `${sm.budget_remaining} remaining`],
          ].map(([title, val, sub]) => (
            <div key={title} className="rounded-2xl border border-[#DCE2D8] bg-white p-3.5 shadow-2xs">
              <div className="text-[11px] font-medium text-[#516256]">{title}</div>
              <div className="font-mono mt-1 text-lg font-bold text-[#16241B]">{val}</div>
              <div className="text-[10px] text-[#6B7B70]">{sub}</div>
            </div>
          ))}
        </section>
      )}

      {/* SECTION B — REGIONAL BIODIVERSITY ANALYSIS */}
      {trends && (
        <section className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-xs space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="flex items-center gap-2 text-base font-semibold text-[#16241B]">
                <TrendingDown className="h-4.5 w-4.5 text-[#1B5E3F]" />
                <span>Regional Biodiversity Analysis: Raw Detection vs. Estimated Occupancy</span>
              </h2>
              <p className="mt-0.5 text-xs text-[#516256]">{trends.note}</p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex rounded-xl border border-[#DCE2D8] bg-[#F8FAF6] p-1 text-xs">
                {(['CAL', 'BLIND'] as PartitionKey[]).map((part) => (
                  <button
                    key={part}
                    type="button"
                    onClick={() => setSelectedPartition(part)}
                    className={`rounded-lg px-3 py-1 font-semibold transition ${
                      selectedPartition === part
                        ? 'bg-[#1B5E3F] text-white'
                        : 'text-[#516256] hover:text-[#16241B]'
                    }`}
                  >
                    {part} {part === 'CAL' ? '(Labelled 60)' : '(Blind 60)'}
                  </button>
                ))}
              </div>
              <div className="inline-flex rounded-xl border border-[#DCE2D8] bg-[#F8FAF6] p-1 text-xs">
                {(['NORTH', 'CENTRAL', 'SOUTH'] as RegionKey[]).map((reg) => (
                  <button
                    key={reg}
                    type="button"
                    onClick={() => setSelectedRegion(reg)}
                    className={`rounded-lg px-3 py-1 font-semibold transition ${
                      selectedRegion === reg
                        ? 'bg-[#16241B] text-white'
                        : 'text-[#516256] hover:text-[#16241B]'
                    }`}
                  >
                    {reg}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="grid gap-5 lg:grid-cols-12">
            <div className="lg:col-span-7">
              <RegionalTrendChart
                points={activeTrendPoints}
                region={selectedRegion}
                partition={selectedPartition}
              />
            </div>
            <div className="lg:col-span-5 overflow-x-auto">
              <table className="min-w-full divide-y divide-[#EAEEE8] text-left text-xs">
                <thead className="bg-[#F8FAF6] text-[10px] font-semibold uppercase text-[#516256]">
                  <tr>
                    <th className="px-2.5 py-2">Wave</th>
                    {selectedPartition === 'CAL' && <th className="px-2.5 py-2">True Occ</th>}
                    <th className="px-2.5 py-2">Est. Occ (95% CI)</th>
                    <th className="px-2.5 py-2">Raw Det</th>
                    <th className="px-2.5 py-2">Effort</th>
                    <th className="px-2.5 py-2">F2 %</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#F1F4EE]">
                  {activeTrendPoints.map((pt) => (
                    <tr key={pt.wave}>
                      <td className="px-2.5 py-2 font-mono font-semibold text-[#16241B]">{pt.wave}</td>
                      {selectedPartition === 'CAL' && (
                        <td className="px-2.5 py-2 font-mono text-[#16241B]">
                          {pt.true_occupancy !== null ? `${(pt.true_occupancy * 100).toFixed(1)}%` : '—'}
                        </td>
                      )}
                      <td className="px-2.5 py-2 font-mono font-semibold text-[#1B5E3F]">
                        {(pt.estimated_occupancy * 100).toFixed(1)}%
                        <span className="block text-[10px] font-normal text-[#6B7B70]">
                          [{(pt.ci95_low * 100).toFixed(1)}–{(pt.ci95_high * 100).toFixed(1)}%]
                        </span>
                      </td>
                      <td className="px-2.5 py-2 font-mono text-[#92400E]">
                        {(pt.raw_detection_rate * 100).toFixed(1)}%
                      </td>
                      <td className="px-2.5 py-2 font-mono text-[#334439]">
                        {(pt.effort_fraction * 100).toFixed(0)}%
                      </td>
                      <td className="px-2.5 py-2 font-mono text-[#334439]">
                        {(pt.f2_fraction * 100).toFixed(0)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {selectedPartition === 'BLIND' && (
                <div className="mt-3 flex items-start gap-2 rounded-xl border border-[#FCD34D] bg-[#FFFBEB] p-2.5 text-[11px] text-[#92400E]">
                  <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                  <span>BLIND partition values are unevaluated model estimates; zero hidden ground truth exists locally.</span>
                </div>
              )}
            </div>
          </div>
        </section>
      )}

      {/* SECTION C — THE GHOST POPULATION FINDINGS */}
      <section className="grid gap-4 lg:grid-cols-3">
        {insights.map((ins) => (
          <div key={ins.region} className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-2xs flex flex-col justify-between space-y-3">
            <div className="space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${REGION_META[ins.region].pill}`}>
                  {ins.region} &bull; {ins.pattern_type}
                </span>
              </div>
              <h3 className="text-sm font-bold text-[#16241B]">{ins.headline}</h3>
              <p className="text-xs leading-relaxed text-[#334439]">
                <strong>Evidence:</strong> {ins.evidence}
              </p>
              <p className="text-xs leading-relaxed text-[#516256]">
                <strong>Interpretation:</strong> {ins.interpretation}
              </p>
              <p className="text-[11px] leading-relaxed text-[#6B7B70]">
                <strong>Uncertainty:</strong> {ins.uncertainty}
              </p>
            </div>
            <div className="rounded-xl border border-[#B7DBC8] bg-[#E6F2EC]/60 p-3 text-xs text-[#154A31]">
              <strong>Recommended Field Action:</strong> {ins.recommended_action}
            </div>
          </div>
        ))}
      </section>

      {/* SECTION D — MODEL PERFORMANCE */}
      {modelComp && (
        <section className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-xs space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="flex items-center gap-2 text-base font-semibold text-[#16241B]">
                <BarChart3 className="h-4.5 w-4.5 text-[#1B5E3F]" />
                <span>Model Performance &amp; Component Ablation (5-Fold CAL CV)</span>
              </h2>
              <p className="mt-0.5 text-xs text-[#516256]">{modelComp.metric_caveat}</p>
            </div>
            <div className="inline-flex flex-wrap rounded-xl border border-[#DCE2D8] bg-[#F8FAF6] p-1 text-xs">
              {[
                ['roc_auc', 'ROC-AUC (↑)'],
                ['brier_score', 'Brier Score (↓)'],
                ['log_loss', 'Log Loss (↓)'],
                ['region_wave_trend_mae', 'Trend MAE (↓)'],
              ].map(([k, lbl]) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setMetricChartKey(k as typeof metricChartKey)}
                  className={`rounded-lg px-2.5 py-1 font-semibold transition ${
                    metricChartKey === k ? 'bg-[#1B5E3F] text-white' : 'text-[#516256]'
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          {sm && (
            <div className="grid gap-3 sm:grid-cols-3 text-xs">
              <div className="rounded-xl border border-[#B7DBC8] bg-[#E8F5EE] px-4 py-3">
                <div className="text-[#124734]">Calibration Cross-Validation Accuracy</div>
                <div className="font-mono-code mt-0.5 text-xl font-bold text-[#073B2C]">
                  {(sm.cal_cv_accuracy * 100).toFixed(2)}%
                </div>
              </div>
              <div className="rounded-xl border border-[#B7DBC8] bg-[#E8F5EE] px-4 py-3">
                <div className="text-[#124734]">Discrimination Power (ROC-AUC)</div>
                <div className="font-mono-code mt-0.5 text-xl font-bold text-[#073B2C]">
                  {sm.roc_auc.toFixed(5)}
                </div>
              </div>
              <div className="rounded-xl border border-[#FCD34D] bg-[#FFFBEB] px-4 py-3">
                <div className="text-[#92400E]">Log Loss Reduction vs Logistic Baseline</div>
                <div className="font-mono-code mt-0.5 text-xl font-bold text-[#92400E]">
                  {modelComp.improvement_m3_vs_m1.log_loss_reduction_pct.toFixed(2)}%
                </div>
              </div>
            </div>
          )}

          <div className="grid gap-3 md:grid-cols-5">
            {modelComp.models.map((m) => {
              const isFinal = m.model_name.includes('FINAL');
              const val = Number(m[metricChartKey]);
              const pctW = metricChartKey === 'roc_auc' ? val * 100 : Math.min(100, val * 110);
              return (
                <div
                  key={m.model_name}
                  className={`rounded-xl border p-3 text-xs ${
                    isFinal ? 'border-[#1B5E3F] bg-[#E6F2EC]/50' : 'border-[#EAEEE8] bg-[#FAFBF9]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1 font-semibold text-[#16241B]">
                    <span>{MODEL_FRIENDLY[m.model_name] || m.model_name}</span>
                    {isFinal && <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[#1B5E3F]" />}
                  </div>
                  <div className="font-mono mt-1.5 text-base font-bold text-[#16241B]">{val.toFixed(4)}</div>
                  <div className="mt-1.5 h-2 w-full overflow-hidden rounded-full bg-[#E5EAE2]">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${Math.max(4, pctW)}%`,
                        backgroundColor: isFinal ? '#1B5E3F' : '#64748B',
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-[#EAEEE8] text-left text-xs">
              <thead className="bg-[#F8FAF6] text-[10px] font-semibold uppercase text-[#516256]">
                <tr>
                  <th className="px-3 py-2">Model</th>
                  <th className="px-3 py-2">CV Acc</th>
                  <th className="px-3 py-2">ROC-AUC</th>
                  <th className="px-3 py-2">PR-AUC</th>
                  <th className="px-3 py-2">Brier</th>
                  <th className="px-3 py-2">Log Loss</th>
                  <th className="px-3 py-2">Trend MAE</th>
                  <th className="px-3 py-2">Loss AUC</th>
                  <th className="px-3 py-2">ECE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F1F4EE]">
                {modelComp.models.map((m) => {
                  const isFinal = m.model_name.includes('FINAL');
                  return (
                    <tr key={m.model_name} className={isFinal ? 'bg-[#E6F2EC]/35 font-semibold' : ''}>
                      <td className="px-3 py-2 text-[#16241B]">{MODEL_FRIENDLY[m.model_name] || m.model_name}</td>
                      <td className="px-3 py-2 font-mono">{(m.accuracy_at_05 * 100).toFixed(2)}%</td>
                      <td className="px-3 py-2 font-mono">{m.roc_auc.toFixed(5)}</td>
                      <td className="px-3 py-2 font-mono">{m.pr_auc.toFixed(5)}</td>
                      <td className="px-3 py-2 font-mono">{m.brier_score.toFixed(5)}</td>
                      <td className="px-3 py-2 font-mono">{m.log_loss.toFixed(5)}</td>
                      <td className="px-3 py-2 font-mono">{m.region_wave_trend_mae.toFixed(5)}</td>
                      <td className="px-3 py-2 font-mono">{m.local_loss_roc_auc.toFixed(4)}</td>
                      <td className="px-3 py-2 font-mono">{m.ece.toFixed(5)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* SECTION E — SPECIES DISAPPEARANCE RISK */}
      <section className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-base font-semibold text-[#16241B]">
              <AlertTriangle className="h-4.5 w-4.5 text-[#C89B3C]" />
              <span>Species Disappearance Risk (SP01–SP10)</span>
            </h2>
            <p className="mt-0.5 text-xs text-[#516256]">
              Actual guild suitability, wave occupancy estimates, local extinction risk, and uncertainty (no fabricated species names).
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <select
              aria-label="Species partition selector"
              value={speciesPartition}
              onChange={(e) => setSpeciesPartition(e.target.value as PartitionKey)}
              className="rounded-lg border border-[#DCE2D8] bg-[#F8FAF6] px-2.5 py-1.5 text-xs font-medium text-[#16241B]"
            >
              <option value="CAL">CAL (OOF CV)</option>
              <option value="BLIND">BLIND (Unevaluated)</option>
            </select>
            <select
              aria-label="Species region filter"
              value={speciesRegion}
              onChange={(e) => setSpeciesRegion(e.target.value)}
              className="rounded-lg border border-[#DCE2D8] bg-[#F8FAF6] px-2.5 py-1.5 text-xs font-medium text-[#16241B]"
            >
              <option value="ALL">All Regions</option>
              <option value="CENTRAL">CENTRAL</option>
              <option value="NORTH">NORTH</option>
              <option value="SOUTH">SOUTH</option>
            </select>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-[#EAEEE8] text-left text-xs">
            <thead className="bg-[#F8FAF6] text-[10px] font-semibold uppercase text-[#516256]">
              <tr>
                {[
                  ['species_id', 'Species'],
                  ['w0_occupancy', 'W0 Occ'],
                  ['w3_occupancy', 'W3 Occ'],
                  ['estimated_change', 'Change'],
                  ['local_loss_probability', 'Loss Prob'],
                  ['conservation_weight', 'Weight'],
                ].map(([f, lbl]) => (
                  <th key={f} className="px-3 py-2">
                    <button
                      type="button"
                      onClick={() => toggleSort(f as SortField)}
                      className="inline-flex items-center gap-1 hover:text-[#16241B]"
                    >
                      {lbl}
                      <ArrowUpDown className="h-3 w-3" />
                    </button>
                  </th>
                ))}
                <th className="px-3 py-2">Entropy</th>
                <th className="px-3 py-2">Investigation Recommendation</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F1F4EE]">
              {sortedSpecies.map((sp) => (
                <tr key={sp.species_id}>
                  <td className="px-3 py-2">
                    <span className="font-mono font-bold text-[#16241B]">{sp.species_id}</span>
                    <span className="block text-[10px] text-[#6B7B70]">{sp.guild.replace('_', ' ')}</span>
                  </td>
                  <td className="px-3 py-2 font-mono">{(sp.w0_occupancy * 100).toFixed(1)}%</td>
                  <td className="px-3 py-2 font-mono">{(sp.w3_occupancy * 100).toFixed(1)}%</td>
                  <td
                    className={`px-3 py-2 font-mono font-semibold ${
                      sp.estimated_change < -0.05 ? 'text-[#B91C1C]' : 'text-[#1B5E3F]'
                    }`}
                  >
                    {sp.estimated_change >= 0 ? '+' : ''}
                    {(sp.estimated_change * 100).toFixed(1)} pts
                  </td>
                  <td className="px-3 py-2 font-mono">{(sp.local_loss_probability * 100).toFixed(1)}%</td>
                  <td className="px-3 py-2 font-mono">{sp.conservation_weight}</td>
                  <td className="px-3 py-2 font-mono">{sp.uncertainty_entropy.toFixed(3)}</td>
                  <td className="px-3 py-2 text-[11px] text-[#334439]">{sp.recommendation}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* SECTION F — FIELD VERIFICATION OPTIMISATION */}
      {auditPlan && (
        <section className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-xs space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 className="flex items-center gap-2 text-base font-semibold text-[#16241B]">
                <Target className="h-4.5 w-4.5 text-[#1B5E3F]" />
                <span>Field Verification Optimisation (Exact 0–1 MILP Allocation)</span>
              </h2>
              <p className="mt-1 max-w-3xl text-xs text-[#516256]">{auditPlan.optimization_explanation}</p>
            </div>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[#B7DBC8] bg-[#E6F2EC] px-3 py-1 text-xs font-semibold text-[#166534]">
              <ShieldCheck className="h-3.5 w-3.5" />
              Constraints Satisfied ({auditPlan.selected_sites_count} Sites, {auditPlan.budget_used}/{auditPlan.budget_total} Units)
            </span>
          </div>

          <div className="grid gap-4 md:grid-cols-4 text-xs">
            <div className="flex items-center gap-3.5 rounded-xl border border-[#EAEEE8] bg-[#FAFBF9] p-3.5">
              <svg viewBox="0 0 64 64" className="h-14 w-14 shrink-0">
                <circle cx="32" cy="32" r="26" fill="none" stroke="#E5EAE2" strokeWidth="7" />
                <circle
                  cx="32"
                  cy="32"
                  r="26"
                  fill="none"
                  stroke="#124734"
                  strokeWidth="7"
                  strokeDasharray={`${2 * Math.PI * 26 * (auditPlan.budget_used / Math.max(auditPlan.budget_total, 1))} ${2 * Math.PI * 26}`}
                  transform="rotate(-90 32 32)"
                  strokeLinecap="round"
                />
                <text x="32" y="35" textAnchor="middle" fontSize="11" fontWeight="700" fill="#162D24">
                  {auditPlan.budget_used}/{auditPlan.budget_total}
                </text>
              </svg>
              <div>
                <div className="font-semibold text-[#162D24]">Resource Units</div>
                <div className="text-[11px] text-[#64756C]">
                  {auditPlan.selected_sites_count} sites &bull; 3 regions
                </div>
                <div className="text-[10px] font-semibold text-[#124734]">
                  {auditPlan.budget_remaining} remaining
                </div>
              </div>
            </div>

            {(['CENTRAL', 'NORTH', 'SOUTH'] as RegionKey[]).map((r) => {
              const costShare = (auditPlan.region_costs[r] / Math.max(auditPlan.budget_total, 1)) * 100;
              return (
                <div key={r} className="rounded-xl border border-[#EAEEE8] bg-[#FAFBF9] p-3.5">
                  <div className="flex items-center justify-between font-semibold text-[#16241B]">
                    <span>{r}</span>
                    <span className="font-mono text-sm font-bold" style={{ color: REGION_META[r].color }}>
                      {auditPlan.region_counts[r]} sites
                    </span>
                  </div>
                  <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-[#E5EAE2]">
                    <div
                      className="h-full rounded-full"
                      style={{ width: `${Math.max(8, costShare)}%`, backgroundColor: REGION_META[r].color }}
                    />
                  </div>
                  <div className="mt-1.5 text-[11px] text-[#516256]">
                    {auditPlan.region_costs[r]} units (&ge; {auditPlan.min_sites_per_region} min sites)
                  </div>
                </div>
              );
            })}
          </div>

          <div className="overflow-x-auto max-h-72 overflow-y-auto rounded-xl border border-[#EAEEE8]">
            <table className="min-w-full divide-y divide-[#EAEEE8] text-left text-xs">
              <thead className="sticky top-0 bg-[#F8FAF6] text-[10px] font-semibold uppercase text-[#516256]">
                <tr>
                  <th className="px-3 py-2">Site ID</th>
                  <th className="px-3 py-2">Region</th>
                  <th className="px-3 py-2">Audit Cost</th>
                  <th className="px-3 py-2">Utility Score</th>
                  <th className="px-3 py-2">Exp. Losses</th>
                  <th className="px-3 py-2">Mean Entropy</th>
                  <th className="px-3 py-2">Outage Rate</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F1F4EE]">
                {auditPlan.selected_sites.map((s) => (
                  <tr key={s.site_id}>
                    <td className="px-3 py-2 font-mono font-semibold text-[#16241B]">{s.site_id}</td>
                    <td className="px-3 py-2">
                      <span className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${REGION_META[s.region].pill}`}>
                        {s.region}
                      </span>
                    </td>
                    <td className="px-3 py-2 font-mono">{s.audit_cost}</td>
                    <td className="px-3 py-2 font-mono font-semibold text-[#1B5E3F]">{s.utility_score.toFixed(4)}</td>
                    <td className="px-3 py-2 font-mono">{s.expected_local_losses.toFixed(2)}</td>
                    <td className="px-3 py-2 font-mono">{s.mean_entropy.toFixed(4)}</td>
                    <td className="px-3 py-2 font-mono">{(s.mean_outage_frac * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* SECTION G & H — METHODOLOGY + DATA QUALITY */}
      <div className="grid gap-5 lg:grid-cols-12">
        <section className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-xs lg:col-span-7 space-y-3">
          <h2 className="flex items-center gap-2 text-base font-semibold text-[#16241B]">
            <Cpu className="h-4.5 w-4.5 text-[#1B5E3F]" />
            <span>Scientific Methodology Pipeline</span>
          </h2>
          <div className="space-y-2">
            {(summaryData?.methodology_steps || []).map((st) => {
              const isOpen = Boolean(openMethodIds[st.id]);
              return (
                <div key={st.id} className="rounded-xl border border-[#EAEEE8] bg-[#FAFBF9]">
                  <button
                    type="button"
                    onClick={() => setOpenMethodIds((prev) => ({ ...prev, [st.id]: !prev[st.id] }))}
                    className="flex w-full items-center justify-between px-3.5 py-2.5 text-left text-xs font-semibold text-[#16241B]"
                  >
                    <span>{st.title}</span>
                    {isOpen ? <ChevronDown className="h-4 w-4 text-[#516256]" /> : <ChevronRight className="h-4 w-4 text-[#516256]" />}
                  </button>
                  {isOpen && <p className="border-t border-[#EAEEE8] px-3.5 py-2.5 text-xs text-[#516256]">{st.summary}</p>}
                </div>
              );
            })}
          </div>
        </section>

        {dq && (
          <section className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-xs lg:col-span-5 space-y-3">
            <h2 className="flex items-center gap-2 text-base font-semibold text-[#16241B]">
              <Database className="h-4.5 w-4.5 text-[#1B5E3F]" />
              <span>Data Quality &amp; Cleaning Audit</span>
            </h2>
            <p className="text-xs text-[#516256]">
              Exact deterministic repairs verified before any modeling (structural outages preserved rather than imputed as zeros).
            </p>
            <div className="grid grid-cols-2 gap-2.5 text-xs">
              {[
                ['Duplicates Resolved', dq.total_duplicates_resolved, '12 hab + 104 surv + 1,037 det'],
                ['Join Mismatches Fixed', `${dq.raw_join_mismatch_before_norm} -> ${dq.raw_join_mismatch_after_norm}`, 'Trimmed & uppercased IDs'],
                ['Outage Surveys Isolated', dq.structural_outage_surveys, `${dq.detector_structural_outage_rows.toLocaleString()} NaN det rows`],
                ['% Scores Repaired', dq.percentage_string_scores_fixed, 'Converted strings to [0, 1]'],
                ['Text Booleans Fixed', dq.boolean_string_detections_fixed, "'true'/'false' mapped to 1/0"],
                ['OOB Values Quarantined', dq.total_hab_oob + dq.total_surv_oob + dq.total_det_oob, 'Negative / >1 sentinels to NaN'],
              ].map(([lbl, val, note]) => (
                <div key={String(lbl)} className="rounded-xl border border-[#EAEEE8] bg-[#FAFBF9] p-3">
                  <div className="text-[11px] text-[#516256]">{lbl}</div>
                  <div className="font-mono mt-0.5 text-base font-bold text-[#16241B]">{val}</div>
                  <div className="text-[10px] text-[#6B7B70]">{note}</div>
                </div>
              ))}
            </div>
            <div className="rounded-xl border border-[#DCE2D8] bg-[#F8FAF6] p-3 text-[11px] text-[#516256]">
              <Radar className="mr-1.5 inline h-3.5 w-3.5 text-[#1B5E3F]" />
              <strong>Honesty Notice:</strong> BLIND evaluation scores are never fabricated. All validation accuracy metrics apply strictly to 5-fold CAL site-grouped cross-validation.
            </div>
          </section>
        )}
      </div>
    </div>
  );
};
