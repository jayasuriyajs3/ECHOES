import React, { useState } from 'react';
import {
  AssessmentCategory,
  AssessmentDistributionItem,
  PriorityDistributionItem,
  PriorityLevel,
  SpeciesDistributionItem,
  TimelineItem,
} from '../types/api';

const DONUT_COLORS: Record<AssessmentCategory, string> = {
  KNOWN: '#1B5E3F',
  POTENTIALLY_UNFAMILIAR: '#6D28D9',
  AMBIGUOUS: '#D97706',
  NOISE: '#64748B',
  INSUFFICIENT_EVIDENCE: '#3B82F6',
};

const PRIORITY_BAR_COLORS: Record<PriorityLevel, string> = {
  CRITICAL: '#DC2626',
  HIGH: '#EA580C',
  MEDIUM: '#D97706',
  LOW: '#64748B',
};

export const InteractiveAssessmentDonut: React.FC<{
  items: AssessmentDistributionItem[];
  total: number;
}> = ({ items, total }) => {
  const [hovered, setHovered] = useState<AssessmentDistributionItem | null>(null);

  if (total <= 0 || items.length === 0) {
    return <p className="mt-4 text-xs text-[#6B7B70]">No independent observations yet.</p>;
  }

  const radius = 56;
  const circumference = 2 * Math.PI * radius;
  let cumulativeFrac = 0;

  const activeItem = hovered ?? items[0];
  const activePct = ((activeItem.count / total) * 100).toFixed(1);

  return (
    <div className="flex flex-col items-center gap-4 sm:flex-row sm:items-center">
      <div className="relative flex shrink-0 items-center justify-center">
        <svg width={150} height={150} viewBox="0 0 150 150" role="img" aria-label="Investigation outcome donut chart">
          <g transform="rotate(-90 75 75)">
            {items.map((item) => {
              const frac = item.count / total;
              const dashLen = frac * circumference;
              const dashOffset = -cumulativeFrac * circumference;
              cumulativeFrac += frac;
              const isActive = hovered?.assessment === item.assessment;
              return (
                <circle
                  key={item.assessment}
                  cx={75}
                  cy={75}
                  r={radius}
                  fill="transparent"
                  stroke={DONUT_COLORS[item.assessment] || '#1B5E3F'}
                  strokeWidth={isActive ? 22 : 18}
                  strokeDasharray={`${dashLen} ${circumference}`}
                  strokeDashoffset={dashOffset}
                  className="cursor-pointer transition-all"
                  onMouseEnter={() => setHovered(item)}
                  onMouseLeave={() => setHovered(null)}
                />
              );
            })}
          </g>
        </svg>
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-center">
          <span className="font-mono-code text-xl font-bold text-[#16241B]">{activeItem.count}</span>
          <span className="text-[10px] font-semibold uppercase tracking-wide text-[#516256]">
            {activePct}%
          </span>
        </div>
      </div>

      <div className="w-full space-y-2">
        <div className="rounded-lg bg-[#F6F7F4] px-3 py-1.5 text-[11px] text-[#334439]">
          <strong className="text-[#16241B]">{activeItem.assessment.replace(/_/g, ' ')}</strong>: {activeItem.count}{' '}
          independent observation(s) ({activePct}%)
        </div>
        {items.map((item) => (
          <button
            key={item.assessment}
            type="button"
            onMouseEnter={() => setHovered(item)}
            onMouseLeave={() => setHovered(null)}
            onClick={() => setHovered(item)}
            className="flex w-full items-center justify-between rounded-md px-2 py-1 text-left text-xs transition hover:bg-[#F3F6F1]"
          >
            <span className="flex items-center gap-2 font-medium text-[#16241B]">
              <span
                className="h-2.5 w-2.5 shrink-0 rounded-full"
                style={{ backgroundColor: DONUT_COLORS[item.assessment] || '#1B5E3F' }}
              />
              {item.assessment.replace(/_/g, ' ')}
            </span>
            <span className="font-mono-code text-[#516256]">
              {item.count} ({((item.count / total) * 100).toFixed(0)}%)
            </span>
          </button>
        ))}
      </div>
    </div>
  );
};

export const InteractiveSpeciesChart: React.FC<{
  species: SpeciesDistributionItem[];
  emptyMessage?: string;
  barColor?: string;
  nounLabel?: string;
}> = ({
  species,
  emptyMessage = 'No confirmed KNOWN species observations recorded yet.',
  barColor = '#1B5E3F',
  nounLabel = 'confirmed',
}) => {
  const [selected, setSelected] = useState<SpeciesDistributionItem | null>(null);

  if (species.length === 0) {
    return <p className="mt-4 text-xs text-[#6B7B70]">{emptyMessage}</p>;
  }

  const maxCount = Math.max(1, ...species.map((s) => s.count));
  const active = selected ?? species[0];

  return (
    <div className="space-y-3">
      <div className="rounded-xl border border-[#E5EAE2] bg-[#FAFBF9] px-3 py-2 text-xs text-[#334439]">
        Selected: <strong className="text-[#16241B]">{active.common_name}</strong>{' '}
        {active.scientific_name && <span className="italic text-[#516256]">({active.scientific_name})</span>} &mdash;{' '}
        <span className="font-mono-code font-semibold text-[#16241B]">
          {active.count} {nounLabel}, mean {(active.mean_confidence * 100).toFixed(1)}%
        </span>
      </div>

      <div className="space-y-2.5">
        {species.map((item) => {
          const widthPct = Math.max(8, (item.count / maxCount) * 100);
          const confPct = Math.round(item.mean_confidence * 100);
          return (
            <button
              key={item.species_code}
              type="button"
              onMouseEnter={() => setSelected(item)}
              onClick={() => setSelected(item)}
              className="block w-full rounded-lg p-1.5 text-left transition hover:bg-[#F3F8F5]"
            >
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="font-medium text-[#16241B]">
                  {item.common_name}
                  {item.scientific_name && (
                    <span className="ml-1.5 italic text-[11px] text-[#6B7B70]">({item.scientific_name})</span>
                  )}
                </span>
                <span className="font-mono-code shrink-0 text-[#516256]">
                  {item.count} &bull; {confPct}%
                </span>
              </div>
              <div className="mt-1 flex h-2.5 w-full overflow-hidden rounded-full bg-[#EFF2EC]">
                <div
                  className="h-full rounded-full transition-all"
                  style={{ width: `${widthPct}%`, backgroundColor: barColor }}
                />
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
};

export const InteractivePriorityChart: React.FC<{
  items: PriorityDistributionItem[];
  total: number;
}> = ({ items, total }) => {
  if (items.length === 0 || total <= 0) {
    return <p className="mt-4 text-xs text-[#6B7B70]">No priority data available yet.</p>;
  }
  const maxVal = Math.max(1, ...items.map((x) => x.count));
  return (
    <div className="space-y-2.5">
      {items.map((item) => (
        <div key={item.priority} className="space-y-1">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-[#16241B]">{item.priority}</span>
            <span className="font-mono-code text-[#516256]">
              {item.count} ({((item.count / total) * 100).toFixed(0)}%)
            </span>
          </div>
          <div className="h-2.5 w-full overflow-hidden rounded-full bg-[#EFF2EC]">
            <div
              className="h-full rounded-full"
              style={{
                width: `${Math.max(8, (item.count / maxVal) * 100)}%`,
                backgroundColor: PRIORITY_BAR_COLORS[item.priority] || '#64748B',
              }}
            />
          </div>
        </div>
      ))}
    </div>
  );
};

export const InteractiveTimelineChart: React.FC<{ timeline: TimelineItem[] }> = ({ timeline }) => {
  const [hovered, setHovered] = useState<TimelineItem | null>(null);

  if (timeline.length === 0) {
    return <p className="mt-4 text-xs text-[#6B7B70]">No timeline records yet.</p>;
  }

  const maxTotal = Math.max(1, ...timeline.map((t) => t.total));
  const active = hovered ?? timeline[timeline.length - 1];

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#E5EAE2] bg-[#FAFBF9] px-3 py-2 text-xs">
        <span className="font-mono-code font-semibold text-[#16241B]">{active.date}</span>
        <span className="font-mono-code text-[#516256]">
          Independent {active.total} &bull; Known {active.known} &bull; Unfam {active.potentially_unfamiliar} &bull;
          Ambig {active.ambiguous}
        </span>
      </div>

      <div className="flex h-36 items-end gap-2 rounded-xl border border-[#EAEEE8] bg-[#FCFDFB] px-3 pt-4 pb-2">
        {timeline.map((day) => {
          const totalH = Math.max(12, Math.round((day.total / maxTotal) * 96));
          const knownH = day.total > 0 ? Math.round((day.known / day.total) * totalH) : 0;
          const unfamH = day.total > 0 ? Math.round((day.potentially_unfamiliar / day.total) * totalH) : 0;
          const otherH = Math.max(0, totalH - knownH - unfamH);
          return (
            <button
              key={day.date}
              type="button"
              onMouseEnter={() => setHovered(day)}
              onClick={() => setHovered(day)}
              className="group flex flex-1 flex-col items-center gap-1 focus:outline-none"
            >
              <div className="flex w-full max-w-[38px] flex-col-reverse overflow-hidden rounded-t-md border border-[#DCE2D8]">
                {knownH > 0 && <div style={{ height: `${knownH}px` }} className="w-full bg-[#1B5E3F]" />}
                {unfamH > 0 && <div style={{ height: `${unfamH}px` }} className="w-full bg-[#6D28D9]" />}
                {otherH > 0 && <div style={{ height: `${otherH}px` }} className="w-full bg-[#D97706]" />}
              </div>
              <span className="font-mono-code text-[10px] text-[#516256] group-hover:font-bold group-hover:text-[#16241B]">
                {day.date.slice(5)}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
};
