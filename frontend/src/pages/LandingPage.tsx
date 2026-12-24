import React from 'react';
import {
  ArrowRight,
  BarChart3,
  Camera,
  CheckCircle2,
  Compass,
  FileText,
  Layers,
  Mic,
  Radar,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import { BackendConnectionPhase, ModelInfoData, ReadyData, SpeciesResponseData } from '../types/api';

interface Props {
  ready: ReadyData | null;
  connectionPhase: BackendConnectionPhase;
  modelInfo: ModelInfoData | null;
  speciesData: SpeciesResponseData | null;
  onStartInvestigation: () => void;
  onOpenDashboard: () => void;
  onOpenModels: () => void;
  onOpenGhost: () => void;
}

export const LandingPage: React.FC<Props> = ({
  ready,
  connectionPhase,
  modelInfo,
  speciesData,
  onStartInvestigation,
  onOpenDashboard,
  onOpenModels,
  onOpenGhost,
}) => {
  const knownCount = speciesData?.total_known_species ?? 10;

  return (
    <div className="space-y-8">
      {/* Hero Section */}
      <section className="relative overflow-hidden rounded-3xl border border-[#DCE2D8] bg-white p-6 shadow-xs sm:p-10">
        <div className="grid grid-cols-1 items-center gap-8 lg:grid-cols-12">
          <div className="space-y-5 lg:col-span-7">
            <div className="inline-flex items-center gap-2 rounded-full border border-[#B7DBC8] bg-[#E6F2EC] px-3 py-1 text-xs font-semibold text-[#1B5E3F]">
              <Sparkles className="h-3.5 w-3.5" />
              Ooty Hacks 2026 &bull; Mission 02: Beyond the Canopy
            </div>
            <h1 className="font-serif-display text-3xl font-semibold leading-tight tracking-tight text-[#16241B] sm:text-4xl lg:text-5xl">
              Multimodal Wildlife Discovery &amp; Open-Set Investigation
            </h1>
            <p className="max-w-2xl text-sm leading-relaxed text-[#516256] sm:text-base">
              <strong>ECHOES</strong> pairs calibrated EfficientNet-B0 computer vision and Multi-Instance Log-Mel
              bioacoustics with GBIF Western Ghats ecological plausibility checks to recognize known species, surface
              potentially unfamiliar wildlife signals, cluster recurring anomalies, and prioritize scientific field review.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <button
                type="button"
                onClick={onStartInvestigation}
                className="inline-flex items-center gap-2 rounded-xl bg-[#1B5E3F] px-5 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-[#154A31]"
              >
                Launch Investigation Workbench
                <ArrowRight className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={onOpenDashboard}
                className="inline-flex items-center gap-2 rounded-xl border border-[#DCE2D8] bg-[#F8FAF6] px-4 py-3 text-sm font-semibold text-[#16241B] transition hover:bg-[#EFF2EC]"
              >
                <BarChart3 className="h-4 w-4 text-[#1B5E3F]" />
                Session Analytics
              </button>
              <button
                type="button"
                onClick={onOpenModels}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-semibold text-[#1B5E3F] hover:underline"
              >
                Inspect {knownCount} Supported Species
              </button>
            </div>
          </div>

          {/* Live System Snapshot Card */}
          <div className="rounded-2xl border border-[#DCE2D8] bg-[#F8FAF6] p-5 lg:col-span-5">
            <div className="flex items-center justify-between border-b border-[#E5EAE2] pb-3">
              <span className="text-xs font-semibold uppercase tracking-wider text-[#516256]">
                Verified Pipeline Status
              </span>
              <span className="inline-flex items-center gap-1.5 rounded-full bg-[#DCFCE7] px-2.5 py-0.5 text-[11px] font-semibold text-[#166534]">
                <CheckCircle2 className="h-3 w-3" />
                {ready?.ready
                  ? 'Models Loaded'
                  : connectionPhase === 'failed'
                  ? 'Unavailable'
                  : 'Starting Engine'}
              </span>
            </div>

            <dl className="mt-4 grid grid-cols-2 gap-3 text-xs">
              <div className="rounded-xl border border-[#E5EAE2] bg-white p-3">
                <dt className="text-[#516256]">Closed-Set Species</dt>
                <dd className="font-mono-code mt-1 text-lg font-bold text-[#16241B]">{knownCount} Birds</dd>
              </div>
              <div className="rounded-xl border border-[#E5EAE2] bg-white p-3">
                <dt className="text-[#516256]">Output Outcomes</dt>
                <dd className="font-mono-code mt-1 text-lg font-bold text-[#1B5E3F]">5 States</dd>
              </div>
              <div className="rounded-xl border border-[#E5EAE2] bg-white p-3">
                <dt className="text-[#516256]">Vision Temp Scale</dt>
                <dd className="font-mono-code mt-1 text-sm font-semibold text-[#16241B]">
                  {modelInfo ? `T = ${modelInfo.image_model.temperature.toFixed(3)}` : 'Frozen'}
                </dd>
              </div>
              <div className="rounded-xl border border-[#E5EAE2] bg-white p-3">
                <dt className="text-[#516256]">Audio Temp Scale</dt>
                <dd className="font-mono-code mt-1 text-sm font-semibold text-[#16241B]">
                  {modelInfo ? `T = ${modelInfo.audio_model.temperature.toFixed(3)}` : 'Frozen'}
                </dd>
              </div>
            </dl>

            <div className="mt-4 flex items-start gap-2 rounded-xl border border-[#C4B5FD] bg-[#F5F3FF] p-3 text-[11px] text-[#5B21B6]">
              <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
              <span>
                <strong>Scientific Safeguard:</strong> Unfamiliar signals trigger priority field investigation &mdash;
                ECHOES never autonomously claims new species discovery.
              </span>
            </div>
          </div>
        </div>
      </section>

      {/* Bonus Challenge Feature Banner: The Ghost Population */}
      <section className="rounded-3xl border border-[#B7DBC8] bg-linear-to-r from-[#F8FAF6] via-[#FFFFFF] to-[#E6F2EC]/60 p-6 shadow-xs sm:p-7">
        <div className="flex flex-wrap items-center justify-between gap-6">
          <div className="max-w-2xl space-y-2">
            <div className="inline-flex items-center gap-2 rounded-full border border-[#FCD34D] bg-[#FEF3C7] px-3 py-1 text-[11px] font-semibold text-[#92400E]">
              <Radar className="h-3.5 w-3.5" />
              Ooty Hacks 2026 &bull; 12th-Hour Bonus Challenge Integrated
            </div>
            <h2 className="font-serif-display text-xl font-semibold text-[#16241B] sm:text-2xl">
              The Ghost Population: Sampling-Bias &amp; Occupancy Intelligence
            </h2>
            <p className="text-xs leading-relaxed text-[#516256] sm:text-sm">
              Discover what is truly disappearing across <strong>120 forest sites</strong>, <strong>10 species</strong>, and{' '}
              <strong>4 survey waves</strong>. Our Hybrid Dynamic HMM Bayesian model (89.17% CAL CV acc &bull; 0.9515 ROC-AUC)
              separates sensor outages in NORTH and Firmware F2 false-alarm surges in SOUTH from genuine habitat decline
              in CENTRAL, paired with an exact <strong>30/30 MILP</strong> verification allocator.
            </p>
          </div>
          <div className="flex flex-col items-start gap-2 sm:items-end">
            <button
              type="button"
              onClick={onOpenGhost}
              className="inline-flex items-center gap-2 rounded-xl bg-[#16241B] px-5 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-[#1B5E3F]"
            >
              Explore Ghost Population
              <ArrowRight className="h-4 w-4" />
            </button>
            <span className="text-[11px] text-[#516256]">Precomputed &amp; immediately ready without uploading files</span>
          </div>
        </div>
      </section>

      {/* Capability Pillars */}
      <section className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-2xs">
          <div className="mb-3 flex h-9 w-9 items-center justify-center rounded-xl bg-[#E6F2EC] text-[#1B5E3F]">
            <Camera className="h-4.5 w-4.5" />
          </div>
          <h3 className="text-sm font-semibold text-[#16241B]">Calibrated Vision CNN</h3>
          <p className="mt-1 text-xs leading-relaxed text-[#516256]">
            EfficientNet-B0 with temperature scaling, Laplacian blur &amp; brightness quality screening, and embedding
            prototype novelty distances.
          </p>
        </div>

        <div className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-2xs">
          <div className="mb-3 flex h-9 w-9 items-center justify-center rounded-xl bg-[#E6F2EC] text-[#1B5E3F]">
            <Mic className="h-4.5 w-4.5" />
          </div>
          <h3 className="text-sm font-semibold text-[#16241B]">MIL Bioacoustic Pipeline</h3>
          <p className="mt-1 text-xs leading-relaxed text-[#516256]">
            32 kHz mono log-mel spectrogram bags aggregate multi-segment vocalizations while isolating silent windows
            and overlapping calls.
          </p>
        </div>

        <div className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-2xs">
          <div className="mb-3 flex h-9 w-9 items-center justify-center rounded-xl bg-[#E6F2EC] text-[#1B5E3F]">
            <Compass className="h-4.5 w-4.5" />
          </div>
          <h3 className="text-sm font-semibold text-[#16241B]">GBIF Ecological Intelligence</h3>
          <p className="mt-1 text-xs leading-relaxed text-[#516256]">
            Cross-checks candidate species against Western Ghats &amp; Nilgiris spatial/seasonal distributions with strict
            INSUFFICIENT_EVIDENCE protection.
          </p>
        </div>

        <div className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-2xs">
          <div className="mb-3 flex h-9 w-9 items-center justify-center rounded-xl bg-[#E6F2EC] text-[#1B5E3F]">
            <Layers className="h-4.5 w-4.5" />
          </div>
          <h3 className="text-sm font-semibold text-[#16241B]">PDF Reports &amp; Clustering</h3>
          <p className="mt-1 text-xs leading-relaxed text-[#516256]">
            Modality-separated cosine clustering links recurring unfamiliar patterns while generating downloadable
            scientific PDF dossiers.
          </p>
        </div>
      </section>

      {/* Supported Assessment Categories Strip */}
      <section className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-2xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-[#16241B]">
            <FileText className="h-4 w-4 text-[#1B5E3F]" />
            <span>Open-Set Investigation Decision Taxonomy</span>
          </div>
          <span className="text-xs text-[#6B7B70]">Every uploaded observation resolves transparently into one of five states</span>
        </div>
        <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
          {[
            ['KNOWN', 'Matches trained species with high calibrated confidence & prototype proximity.', 'bg-[#DCFCE7] text-[#166534] border-[#86EFAC]'],
            ['POTENTIALLY_UNFAMILIAR', 'Deviates in calibrated confidence, entropy & prototype distance; escalated for review.', 'bg-[#F5F3FF] text-[#5B21B6] border-[#C4B5FD]'],
            ['AMBIGUOUS', 'Borderline margin, quality blur/clipping, or cross-modal disagreement.', 'bg-[#FEF3C7] text-[#92400E] border-[#FCD34D]'],
            ['NOISE', 'Predominantly non-avian / environmental noise or silent recording.', 'bg-[#F1F5F9] text-[#475569] border-[#CBD5E1]'],
            ['INSUFFICIENT_EVIDENCE', 'Corrupt, incomplete, or insufficient ecological/signal coverage.', 'bg-[#E2E8F0] text-[#334155] border-[#94A3B8]'],
          ].map(([title, desc, cls]) => (
            <div key={title} className="rounded-xl border border-[#EAEEE8] bg-[#FAFBF9] p-3">
              <span className={`inline-block rounded-full border px-2 py-0.5 text-[10px] font-semibold ${cls}`}>
                {title}
              </span>
              <p className="mt-2 text-[11px] leading-relaxed text-[#516256]">{desc}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
