import React, { useCallback, useEffect, useState } from 'react';
import { Bird, ChevronDown, ChevronUp, Info, MapPin, RefreshCw, ShieldCheck } from 'lucide-react';
import { fetchSpecies } from '../lib/api';
import { SPECIES_MEDIA } from '../data/speciesMedia';
import { SpeciesResponseData } from '../types/api';
import { AssessmentBadge, ErrorBanner, LoadingCard } from '../components/Badges';

export const SpeciesExplorerPage: React.FC = () => {
  const [data, setData] = useState<SpeciesResponseData | null>(null);
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const sp = await fetchSpecies();
      setData(sp);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load Western Ghats species registry.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  if (loading && !data) {
    return <LoadingCard label="Loading Western Ghats & Nilgiris avian directory..." />;
  }

  return (
    <div className="space-y-6 animate-fade-up">
      <div className="flex flex-wrap items-start justify-between gap-4 rounded-2xl border border-[#DCE2D8] bg-white p-6 shadow-xs">
        <div className="space-y-1.5">
          <div className="inline-flex items-center gap-1.5 rounded-full border border-[#B7DBC8] bg-[#E8F5EE] px-3 py-1 text-[11px] font-semibold text-[#124734]">
            <Bird className="h-3.5 w-3.5" />
            Western Ghats &amp; Nilgiris Closed-Set Reference Scope
          </div>
          <h1 className="font-serif-display text-2xl font-semibold text-[#162D24] sm:text-3xl">
            Wildlife Species Explorer
          </h1>
          <p className="max-w-3xl text-sm text-[#64756C]">
            The 10 validated indicator species recognized directly by our vision and bioacoustic CNNs. Observations falling
            outside these reference distributions trigger open-set novelty escalation instead of forced closed-set labeling.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void load()}
          className="inline-flex items-center gap-1.5 rounded-xl border border-[#DCE2D8] bg-[#F8FAF7] px-3.5 py-2 text-xs font-semibold text-[#162D24] transition hover:bg-[#E8F5EE]"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh Scope
        </button>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {data && (
        <>
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#DCE2D8] bg-white px-5 py-3.5 text-xs">
            <div className="flex flex-wrap items-center gap-2 text-[#64756C]">
              <ShieldCheck className="h-4 w-4 text-[#124734]" />
              <span>
                Supported Target Regions: <strong className="text-[#162D24]">{data.region_focus.join(' & ')}</strong>
              </span>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {data.open_set_categories.map((cat) => (
                <AssessmentBadge key={cat} assessment={cat} />
              ))}
            </div>
          </div>

          <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
            {data.species.map((sp) => {
              const media = SPECIES_MEDIA[sp.species_code];
              const isOpen = Boolean(expanded[sp.species_code]);
              return (
                <article
                  key={sp.species_code}
                  className="group overflow-hidden rounded-2xl border border-[#DCE2D8] bg-white shadow-2xs transition duration-200 hover:-translate-y-0.5 hover:shadow-md flex flex-col justify-between"
                >
                  <div>
                    <div className="relative h-52 w-full overflow-hidden bg-[#E8F5EE]">
                      {media ? (
                        <img
                          src={media.image}
                          alt={`${sp.common_name} (${sp.scientific_name})`}
                          loading="lazy"
                          className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
                        />
                      ) : (
                        <div className="flex h-full items-center justify-center text-[#124734]">
                          <Bird className="h-12 w-12 opacity-40" />
                        </div>
                      )}
                      <div className="absolute inset-x-0 bottom-0 bg-linear-to-t from-[#073B2C]/85 via-[#073B2C]/35 to-transparent p-3.5 text-white">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono-code rounded-md bg-white/20 px-2 py-0.5 text-[10px] font-semibold backdrop-blur-xs">
                            {sp.species_code}
                          </span>
                          <span className="rounded-full bg-[#16A36A] px-2 py-0.5 text-[10px] font-semibold text-white">
                            {sp.role}
                          </span>
                        </div>
                      </div>
                    </div>

                    <div className="p-4 space-y-2">
                      <div>
                        <h3 className="font-serif-display text-lg font-semibold text-[#162D24]">
                          {sp.common_name}
                        </h3>
                        <p className="text-xs italic text-[#64756C]">{sp.scientific_name}</p>
                      </div>

                      <div className="grid grid-cols-2 gap-2 rounded-xl bg-[#F8FAF7] p-2.5 text-[11px] border border-[#EAEEE8]">
                        <div>
                          <span className="text-[#64756C]">Order</span>
                          <div className="font-semibold text-[#162D24] truncate">{sp.order || 'Aves'}</div>
                        </div>
                        <div>
                          <span className="text-[#64756C]">Family</span>
                          <div className="font-semibold text-[#162D24] truncate" title={sp.family}>
                            {sp.family || 'Western Ghats'}
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>

                  <div className="border-t border-[#EAEEE8] px-4 py-2.5 bg-[#FAFBF9]">
                    <button
                      type="button"
                      onClick={() =>
                        setExpanded((prev) => ({ ...prev, [sp.species_code]: !prev[sp.species_code] }))
                      }
                      className="flex w-full items-center justify-between text-xs font-semibold text-[#124734]"
                    >
                      <span className="inline-flex items-center gap-1.5">
                        <Info className="h-3.5 w-3.5" />
                        Ecological Scope &amp; Attribution
                      </span>
                      {isOpen ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                    </button>

                    {isOpen && (
                      <div className="mt-2.5 space-y-1.5 border-t border-[#E5EAE2] pt-2.5 text-[11px] text-[#64756C]">
                        <p>
                          <strong className="text-[#162D24]">Class Index:</strong> #{sp.class_idx} (image &amp; audio closed-set head)
                        </p>
                        {media && (
                          <>
                            <p className="flex items-start gap-1">
                              <MapPin className="mt-0.5 h-3 w-3 shrink-0 text-[#124734]" />
                              <span>{media.place}</span>
                            </p>
                            <p>
                              <strong className="text-[#162D24]">Photo Credit:</strong> {media.photographer} ({media.license})
                            </p>
                          </>
                        )}
                      </div>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
};
