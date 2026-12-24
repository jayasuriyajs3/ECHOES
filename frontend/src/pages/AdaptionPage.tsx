import React, { useCallback, useEffect, useState } from 'react';
import { RefreshCw, Sparkles } from 'lucide-react';
import { fetchAdaptionEvaluation } from '../lib/api';
import { AdaptionEvaluationData } from '../types/api';
import { AdaptionIntelligenceSection } from '../components/AdaptionIntelligenceSection';
import { ErrorBanner, LoadingCard } from '../components/Badges';

export const AdaptionPage: React.FC = () => {
  const [data, setData] = useState<AdaptionEvaluationData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const ev = await fetchAdaptionEvaluation();
      setData(ev);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load Adaption AI evaluation metadata.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  if (loading && !data) {
    return <LoadingCard label="Loading Adaption AI AutoScientist training and holdout evaluation..." />;
  }

  return (
    <div className="space-y-6 animate-fade-up">
      <div className="flex flex-wrap items-start justify-between gap-4 rounded-2xl border border-[#DCE2D8] bg-white p-6 shadow-xs">
        <div className="space-y-1.5">
          <div className="inline-flex items-center gap-1.5 rounded-full border border-[#DDD6FE] bg-[#F5F3FF] px-3 py-1 text-[11px] font-semibold text-[#5B21B6]">
            <Sparkles className="h-3.5 w-3.5" />
            Gemma 3 4B LoRA Fine-Tuning &amp; Scientific Guardrails
          </div>
          <h1 className="font-serif-display text-2xl font-semibold text-[#162D24] sm:text-3xl">
            Adaption AI AutoScientist Intelligence
          </h1>
          <p className="max-w-3xl text-sm text-[#64756C]">
            Transparent separation between curated instruction fine-tuning, our completed 10-record GPU pilot evaluation
            (332 remaining pending), strict schema/scientific guardrails, and the active deterministic production engine.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void load()}
          className="inline-flex items-center gap-1.5 rounded-xl border border-[#DCE2D8] bg-[#F8FAF7] px-3.5 py-2 text-xs font-semibold text-[#162D24] transition hover:bg-[#E8F5EE]"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh Status
        </button>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}
      {data && <AdaptionIntelligenceSection data={data} />}
    </div>
  );
};
