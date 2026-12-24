import React, { useEffect, useState } from 'react';
import {
  ArrowRight,
  Award,
  Camera,
  CheckCircle2,
  Compass,
  Cpu,
  FileCheck2,
  Layers,
  Mic,
  Microscope,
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
  onOpenAdaption: () => void;
  onOpenSpecies: () => void;
}

const useCountUp = (target: number, durationMs = 250) => {
  const [val, setVal] = useState(target);
  useEffect(() => {
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
      setVal(target);
      return;
    }
    let start: number | null = null;
    let raf = 0;
    const step = (ts: number) => {
      if (start === null) start = ts;
      const pct = Math.min(1, (ts - start) / durationMs);
      setVal(Math.round(target * (1 - Math.pow(1 - pct, 3))));
      if (pct < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [target, durationMs]);
  return val;
};

const WORKFLOW_STEPS = [
  { num: '01', title: 'Capture', desc: 'Upload wildlife photographs and field audio recordings.', icon: Camera },
  { num: '02', title: 'Analyse', desc: 'Extract calibrated visual and bioacoustic evidence.', icon: Mic },
  { num: '03', title: 'Correlate', desc: 'Cross-check candidates with GBIF ecological context.', icon: Compass },
  { num: '04', title: 'Investigate', desc: 'Surface unfamiliar patterns and conflicting signals.', icon: Microscope },
  { num: '05', title: 'Verify', desc: 'Generate A4 dossiers and guide scientific verification.', icon: FileCheck2 },
];

export const LandingPage: React.FC<Props> = ({
  ready,
  connectionPhase,
  modelInfo,
  speciesData,
  onStartInvestigation,
  onOpenDashboard,
  onOpenModels,
  onOpenGhost,
  onOpenAdaption,
  onOpenSpecies,
}) => {
  const knownCount = speciesData?.total_known_species ?? 10;
  const nImg = useCountUp(1700);
  const nAud = useCountUp(1742);
  const nSp = useCountUp(14);
  const nSites = useCountUp(120);
  const nDet = useCountUp(57600);
  const nCur = useCountUp(1709);

  return (
    <div className="space-y-8 animate-fade-up">
      {/* Immersive Editorial Wildlife Hero */}
      <section className="relative overflow-hidden rounded-3xl border border-[#124734]/25 bg-[#073B2C] text-white shadow-md">
        <img
          src="/images/ghost-canopy-hero.webp"
          alt="Misty Nilgiris and Western Ghats forest canopy at dawn"
          className="absolute inset-0 h-full w-full object-cover object-center opacity-55"
        />
        <div className="absolute inset-0 bg-linear-to-r from-[#073B2C]/92 via-[#073B2C]/80 to-[#124734]/55" />

        <div className="relative z-10 grid grid-cols-1 items-center gap-8 p-6 sm:p-10 lg:grid-cols-12">
          <div className="space-y-5 lg:col-span-7">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-white/25 bg-white/10 px-3 py-1 text-xs font-semibold text-[#E8F5EE] backdrop-blur-xs">
                <Sparkles className="h-3.5 w-3.5 text-[#C99B45]" />
                Ooty Hacks 2026 &bull; Mission 02
              </span>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-[#C99B45]/50 bg-[#C99B45]/20 px-3 py-1 text-xs font-semibold text-[#FDE68A]">
                <Award className="h-3.5 w-3.5" />
                Team COGNEXA (OTY114)
              </span>
            </div>

            <div className="space-y-2">
              <p className="text-xs font-bold uppercase tracking-[0.2em] text-[#C99B45]">
                ECHOES &bull; Beyond the Canopy
              </p>
              <h1 className="font-serif-display text-3xl font-semibold leading-tight tracking-tight text-white sm:text-4xl lg:text-5xl">
                Multimodal Biodiversity Discovery &amp; Investigation Platform
              </h1>
            </div>

            <p className="max-w-2xl text-sm leading-relaxed text-[#E8F5EE]/90 sm:text-base">
              Identify familiar species, investigate unfamiliar wildlife and uncover hidden ecological changes
              through photographs, acoustic signals and ecological evidence.
            </p>

            {/* Subtle Animated Acoustic Waveform Strip */}
            <div className="flex items-center gap-3 pt-1">
              <div className="flex h-7 items-center gap-1" aria-hidden="true">
                {[0.4, 0.75, 0.55, 0.95, 0.65, 1.0, 0.5, 0.85, 0.6, 0.9, 0.45, 0.75].map((h, i) => (
                  <span
                    key={i}
                    className="animate-wave-bar w-1 rounded-full bg-[#16A36A]"
                    style={{ height: `${Math.round(h * 24)}px`, animationDelay: `${i * 0.11}s` }}
                  />
                ))}
              </div>
              <span className="text-[11px] font-medium text-[#E8F5EE]/80">
                Real-time bioacoustic &amp; vision evidence synthesis
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-3 pt-2">
              <button
                type="button"
                onClick={onStartInvestigation}
                className="inline-flex items-center gap-2 rounded-xl bg-[#16A36A] px-5 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-[#128958]"
              >
                Start Investigation
                <ArrowRight className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={onOpenGhost}
                className="inline-flex items-center gap-2 rounded-xl border border-[#C99B45]/70 bg-[#C99B45] px-5 py-3 text-sm font-semibold text-[#162D24] shadow-sm transition hover:bg-[#d6a953]"
              >
                <Radar className="h-4 w-4" />
                Explore Ghost Population
              </button>
              <button
                type="button"
                onClick={onOpenModels}
                className="inline-flex items-center gap-2 rounded-xl border border-white/25 bg-white/10 px-4 py-3 text-sm font-semibold text-white backdrop-blur-xs transition hover:bg-white/20"
              >
                <Cpu className="h-4 w-4" />
                Explore Model Intelligence
              </button>
            </div>
          </div>

          {/* Live Runtime Status Card */}
          <div className="rounded-2xl border border-white/15 bg-white/95 p-5 text-[#162D24] shadow-lg backdrop-blur-md lg:col-span-5">
            <div className="flex items-center justify-between border-b border-[#E5EAE2] pb-3">
              <span className="text-xs font-semibold uppercase tracking-wider text-[#64756C]">
                Verified Pipeline Status
              </span>
              <span className="inline-flex items-center gap-1.5 rounded-full bg-[#E8F5EE] px-2.5 py-0.5 text-[11px] font-semibold text-[#124734]">
                <CheckCircle2 className="h-3 w-3 text-[#16A36A]" />
                {ready?.ready
                  ? 'Models Loaded'
                  : connectionPhase === 'failed'
                  ? 'Unavailable'
                  : 'Starting Engine'}
              </span>
            </div>

            <dl className="mt-4 grid grid-cols-2 gap-3 text-xs">
              <div className="rounded-xl border border-[#E5EAE2] bg-[#F8FAF7] p-3">
                <dt className="text-[#64756C]">Closed-Set Species</dt>
                <dd className="font-mono-code mt-1 text-lg font-bold text-[#162D24]">{knownCount} Birds</dd>
              </div>
              <div className="rounded-xl border border-[#E5EAE2] bg-[#F8FAF7] p-3">
                <dt className="text-[#64756C]">Output Outcomes</dt>
                <dd className="font-mono-code mt-1 text-lg font-bold text-[#124734]">5 States</dd>
              </div>
              <div className="rounded-xl border border-[#E5EAE2] bg-[#F8FAF7] p-3">
                <dt className="text-[#64756C]">Vision Temp Scale</dt>
                <dd className="font-mono-code mt-1 text-sm font-semibold text-[#162D24]">
                  {modelInfo ? `T = ${modelInfo.image_model.temperature.toFixed(3)}` : 'Frozen'}
                </dd>
              </div>
              <div className="rounded-xl border border-[#E5EAE2] bg-[#F8FAF7] p-3">
                <dt className="text-[#64756C]">Audio Temp Scale</dt>
                <dd className="font-mono-code mt-1 text-sm font-semibold text-[#162D24]">
                  {modelInfo ? `T = ${modelInfo.audio_model.temperature.toFixed(3)}` : 'Frozen'}
                </dd>
              </div>
            </dl>

            <div className="mt-3 flex flex-wrap gap-2">
              <button
                type="button"
                onClick={onOpenSpecies}
                className="flex-1 rounded-xl border border-[#DCE2D8] bg-[#F8FAF7] px-3 py-2 text-xs font-semibold text-[#124734] transition hover:bg-[#E8F5EE]"
              >
                Browse Species Explorer
              </button>
              <button
                type="button"
                onClick={onOpenAdaption}
                className="flex-1 rounded-xl border border-[#DDD6FE] bg-[#F5F3FF] px-3 py-2 text-xs font-semibold text-[#5B21B6] transition hover:bg-[#EDE9FE]"
              >
                Adaption AI Hub
              </button>
              <button
                type="button"
                onClick={onOpenDashboard}
                className="rounded-xl border border-[#DCE2D8] bg-white px-3 py-2 text-xs font-semibold text-[#162D24] transition hover:bg-[#F8FAF7]"
              >
                Analytics
              </button>
            </div>

            <div className="mt-3 flex items-start gap-2 rounded-xl border border-[#C4B5FD] bg-[#F5F3FF] p-3 text-[11px] text-[#5B21B6]">
              <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
              <span>
                <strong>Scientific Safeguard:</strong> Unfamiliar signals trigger field verification &mdash; ECHOES never
                autonomously claims new species discovery.
              </span>
            </div>
          </div>
        </div>
      </section>

      {/* Verified Platform Overview Statistics (Core ECHOES vs Ghost Population separated cleanly) */}
      <section className="grid gap-4 lg:grid-cols-12">
        <div className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-2xs lg:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <span className="text-xs font-bold uppercase tracking-wider text-[#124734]">
              Core ECHOES Biodiversity Corpus &amp; Adaption AI
            </span>
            <span className="text-[11px] text-[#64756C]">Western Ghats &amp; Nilgiris Validated Assets</span>
          </div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {[
              ['Validated Images', nImg.toLocaleString(), '10 Known + 4 Holdout'],
              ['Bird Recordings', nAud.toLocaleString(), 'MIL Log-Mel 32 kHz'],
              ['Studied Species', `${nSp}`, '10 Known + 4 Unfamiliar'],
              ['Curated AI Corpus', nCur.toLocaleString(), 'Adaption Gemma LoRA'],
            ].map(([lbl, val, sub]) => (
              <div key={lbl} className="rounded-xl border border-[#EAEEE8] bg-[#F8FAF7] p-3.5 transition hover:border-[#B7DBC8]">
                <div className="text-[11px] font-medium text-[#64756C]">{lbl}</div>
                <div className="font-mono-code mt-1 text-xl font-bold text-[#124734]">{val}</div>
                <div className="text-[10px] text-[#64756C]">{sub}</div>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-2xl border border-[#C99B45]/45 bg-linear-to-br from-[#FFFBEB]/60 to-white p-5 shadow-2xs lg:col-span-4">
          <div className="flex items-center justify-between gap-2 mb-3">
            <span className="text-xs font-bold uppercase tracking-wider text-[#92400E]">
              Ghost Population Challenge
            </span>
            <button
              type="button"
              onClick={onOpenGhost}
              className="text-[11px] font-semibold text-[#124734] hover:underline"
            >
              Open &rarr;
            </button>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="rounded-xl border border-[#FDE68A] bg-white p-3.5">
              <div className="text-[11px] font-medium text-[#64756C]">Survey Sites</div>
              <div className="font-mono-code mt-1 text-xl font-bold text-[#162D24]">{nSites}</div>
              <div className="text-[10px] text-[#64756C]">60 CAL / 60 BLIND</div>
            </div>
            <div className="rounded-xl border border-[#FDE68A] bg-white p-3.5">
              <div className="text-[11px] font-medium text-[#64756C]">Cleaned Detections</div>
              <div className="font-mono-code mt-1 text-xl font-bold text-[#92400E]">{nDet.toLocaleString()}</div>
              <div className="text-[10px] text-[#64756C]">89.17% CAL CV Acc</div>
            </div>
          </div>
        </div>
      </section>

      {/* 5-Stage Scientific Investigation Workflow */}
      <section className="rounded-2xl border border-[#DCE2D8] bg-white p-6 shadow-2xs">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-serif-display text-lg font-semibold text-[#162D24]">
              Five-Stage Multimodal Investigation Workflow
            </h2>
            <p className="text-xs text-[#64756C]">
              Structured evidence synthesis built for field officers and conservation researchers
            </p>
          </div>
          <button
            type="button"
            onClick={onStartInvestigation}
            className="text-xs font-semibold text-[#124734] hover:underline"
          >
            Try Workbench &rarr;
          </button>
        </div>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          {WORKFLOW_STEPS.map((st) => {
            const Icon = st.icon;
            return (
              <div
                key={st.num}
                className="rounded-2xl border border-[#EAEEE8] bg-[#F8FAF7] p-4 transition duration-150 hover:-translate-y-0.5 hover:border-[#B7DBC8]"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono-code text-xs font-bold text-[#C99B45]">{st.num}</span>
                  <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-[#E8F5EE] text-[#124734]">
                    <Icon className="h-4 w-4" />
                  </div>
                </div>
                <h3 className="mt-3 text-sm font-bold text-[#162D24]">{st.title}</h3>
                <p className="mt-1 text-xs leading-relaxed text-[#64756C]">{st.desc}</p>
              </div>
            );
          })}
        </div>
      </section>

      {/* Supported Assessment Categories Strip */}
      <section className="rounded-2xl border border-[#DCE2D8] bg-white p-5 shadow-2xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-[#162D24]">
            <Layers className="h-4 w-4 text-[#124734]" />
            <span>Open-Set Investigation Decision Taxonomy</span>
          </div>
          <span className="text-xs text-[#64756C]">Every uploaded observation resolves transparently into one of five states</span>
        </div>
        <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
          {[
            ['KNOWN', 'Matches trained species with high calibrated confidence & prototype proximity.', 'bg-[#E8F5EE] text-[#124734] border-[#86EFAC]'],
            ['POTENTIALLY_UNFAMILIAR', 'Deviates in calibrated confidence, entropy & prototype distance; escalated for review.', 'bg-[#F5F3FF] text-[#5B21B6] border-[#C4B5FD]'],
            ['AMBIGUOUS', 'Borderline margin, quality blur/clipping, or cross-modal disagreement.', 'bg-[#FEF3C7] text-[#92400E] border-[#FCD34D]'],
            ['NOISE', 'Predominantly non-avian / environmental noise or silent recording.', 'bg-[#F1F5F9] text-[#475569] border-[#CBD5E1]'],
            ['INSUFFICIENT_EVIDENCE', 'Corrupt, incomplete, or insufficient ecological/signal coverage.', 'bg-[#E2E8F0] text-[#334155] border-[#94A3B8]'],
          ].map(([title, desc, cls]) => (
            <div key={title} className="rounded-xl border border-[#EAEEE8] bg-[#F8FAF7] p-3">
              <span className={`inline-block rounded-full border px-2 py-0.5 text-[10px] font-semibold ${cls}`}>
                {title}
              </span>
              <p className="mt-2 text-[11px] leading-relaxed text-[#64756C]">{desc}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
