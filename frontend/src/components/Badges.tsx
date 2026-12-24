import React from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Compass,
  HelpCircle,
  Loader2,
  ShieldAlert,
  VolumeX,
} from 'lucide-react';
import { AssessmentCategory, PriorityLevel } from '../types/api';

const ASSESSMENT_STYLES: Record<AssessmentCategory, { bg: string; text: string; border: string; label: string }> = {
  KNOWN: {
    bg: 'bg-[#DCFCE7]',
    text: 'text-[#166534]',
    border: 'border-[#86EFAC]',
    label: 'KNOWN SPECIES',
  },
  AMBIGUOUS: {
    bg: 'bg-[#FEF3C7]',
    text: 'text-[#92400E]',
    border: 'border-[#FCD34D]',
    label: 'AMBIGUOUS',
  },
  POTENTIALLY_UNFAMILIAR: {
    bg: 'bg-[#FCE7F3]',
    text: 'text-[#9D174D]',
    border: 'border-[#F9A8D4]',
    label: 'POTENTIALLY UNFAMILIAR',
  },
  NOISE: {
    bg: 'bg-[#F1F5F9]',
    text: 'text-[#475569]',
    border: 'border-[#CBD5E1]',
    label: 'ENVIRONMENTAL NOISE',
  },
  INSUFFICIENT_EVIDENCE: {
    bg: 'bg-[#DBEAFE]',
    text: 'text-[#1E40AF]',
    border: 'border-[#93C5FD]',
    label: 'INSUFFICIENT EVIDENCE',
  },
};

const PRIORITY_STYLES: Record<PriorityLevel, string> = {
  LOW: 'bg-[#F1F5F9] text-[#475569] border-[#CBD5E1]',
  MEDIUM: 'bg-[#FEF3C7] text-[#92400E] border-[#FCD34D]',
  HIGH: 'bg-[#FFEDD5] text-[#9A3412] border-[#FDBA74]',
  CRITICAL: 'bg-[#FEE2E2] text-[#991B1B] border-[#FCA5A5] font-semibold',
};

export const AssessmentBadge: React.FC<{ assessment: AssessmentCategory; size?: 'sm' | 'md' }> = ({
  assessment,
  size = 'sm',
}) => {
  const st = ASSESSMENT_STYLES[assessment] || ASSESSMENT_STYLES.AMBIGUOUS;
  const icon =
    assessment === 'KNOWN' ? (
      <CheckCircle2 className="h-3.5 w-3.5" />
    ) : assessment === 'POTENTIALLY_UNFAMILIAR' ? (
      <ShieldAlert className="h-3.5 w-3.5" />
    ) : assessment === 'NOISE' ? (
      <VolumeX className="h-3.5 w-3.5" />
    ) : assessment === 'INSUFFICIENT_EVIDENCE' ? (
      <Compass className="h-3.5 w-3.5" />
    ) : (
      <HelpCircle className="h-3.5 w-3.5" />
    );

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border font-medium tracking-wide ${st.bg} ${st.text} ${st.border} ${
        size === 'md' ? 'px-3 py-1 text-xs' : 'px-2.5 py-0.5 text-[11px]'
      }`}
    >
      {icon}
      {st.label}
    </span>
  );
};

export const PriorityBadge: React.FC<{ priority: PriorityLevel }> = ({ priority }) => {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-medium tracking-wide ${
        PRIORITY_STYLES[priority] || PRIORITY_STYLES.MEDIUM
      }`}
    >
      {(priority === 'HIGH' || priority === 'CRITICAL') && <AlertTriangle className="h-3 w-3" />}
      PRIORITY: {priority}
    </span>
  );
};

export const QualityBadge: React.FC<{ severity: string }> = ({ severity }) => {
  const cls =
    severity === 'OK'
      ? 'bg-[#E6F2EC] text-[#1B5E3F] border-[#B7DBC8]'
      : severity === 'CAUTION'
      ? 'bg-[#FEF3C7] text-[#92400E] border-[#FCD34D]'
      : 'bg-[#FEE2E2] text-[#991B1B] border-[#FCA5A5]';
  return (
    <span className={`inline-flex items-center rounded-md border px-2 py-0.5 text-[11px] font-medium ${cls}`}>
      Quality: {severity}
    </span>
  );
};

export const ErrorBanner: React.FC<{ message: string; onDismiss?: () => void }> = ({ message, onDismiss }) => (
  <div
    role="alert"
    className="flex items-start justify-between gap-3 rounded-xl border border-[#FCA5A5] bg-[#FEF2F2] px-4 py-3 text-sm text-[#991B1B]"
  >
    <div className="flex items-start gap-2.5">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
      <span>{message}</span>
    </div>
    {onDismiss && (
      <button
        type="button"
        onClick={onDismiss}
        className="text-xs font-medium underline hover:opacity-80"
      >
        Dismiss
      </button>
    )}
  </div>
);

export const LoadingCard: React.FC<{ label?: string }> = ({ label = 'Loading live observatory data...' }) => (
  <div className="flex flex-col items-center justify-center gap-3 rounded-2xl border border-[#DCE2D8] bg-white p-12 text-center shadow-xs">
    <Loader2 className="h-7 w-7 animate-spin text-[#1B5E3F]" />
    <p className="text-sm font-medium text-[#516256]">{label}</p>
  </div>
);

export const EmptyStateCard: React.FC<{
  title: string;
  description: string;
  actionLabel?: string;
  onAction?: () => void;
}> = ({ title, description, actionLabel, onAction }) => (
  <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-[#C7D2C3] bg-white/80 p-10 text-center">
    <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-full bg-[#E6F2EC] text-[#1B5E3F]">
      <Compass className="h-5 w-5" />
    </div>
    <h3 className="text-base font-semibold text-[#16241B]">{title}</h3>
    <p className="mt-1 max-w-md text-sm text-[#516256]">{description}</p>
    {actionLabel && onAction && (
      <button
        type="button"
        onClick={onAction}
        className="mt-4 rounded-lg bg-[#1B5E3F] px-4 py-2 text-sm font-medium text-white shadow-xs transition hover:bg-[#154A31]"
      >
        {actionLabel}
      </button>
    )}
  </div>
);
