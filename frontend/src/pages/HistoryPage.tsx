import React, { useCallback, useEffect, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Download,
  Eye,
  Filter,
  Loader2,
  RefreshCw,
  Trash2,
  X,
} from 'lucide-react';
import {
  downloadReportPdf,
  EchoesApiError,
  fetchObservationDetail,
  fetchObservations,
  fetchReportMetadata,
  removeObservation,
} from '../lib/api';
import { presentListHeading } from '../lib/presentation';
import {
  InvestigationData,
  ObservationListItem,
  PaginatedObservationsData,
} from '../types/api';
import {
  AssessmentBadge,
  EmptyStateCard,
  ErrorBanner,
  LoadingCard,
  PriorityBadge,
} from '../components/Badges';
import { InvestigationDetailView } from '../components/InvestigationDetailView';

interface Props {
  onGoToInvestigate: () => void;
  onDataChanged: () => void;
  refreshToken: number;
}

export const HistoryPage: React.FC<Props> = ({
  onGoToInvestigate,
  onDataChanged,
  refreshToken,
}) => {
  const [data, setData] = useState<PaginatedObservationsData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [assessment, setAssessment] = useState('');
  const [modality, setModality] = useState('');
  const [priority, setPriority] = useState('');
  const [species, setSpecies] = useState('');
  const [sortBy, setSortBy] = useState('created_at');
  const [sortOrder, setSortOrder] = useState<'asc' | 'desc'>('desc');
  const [offset, setOffset] = useState(0);
  const limit = 15;

  const [selectedDetail, setSelectedDetail] = useState<InvestigationData | null>(null);
  const [reportNote, setReportNote] = useState<string | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);

  const loadList = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchObservations({
        assessment: assessment || undefined,
        modality: modality || undefined,
        priority: priority || undefined,
        species: species.trim() || undefined,
        sort_by: sortBy,
        sort_order: sortOrder,
        limit,
        offset,
      });
      setData(res);
    } catch (err) {
      setError(err instanceof EchoesApiError ? err.message : 'Failed to load observation history.');
    } finally {
      setLoading(false);
    }
  }, [assessment, modality, priority, species, sortBy, sortOrder, offset]);

  useEffect(() => {
    void loadList();
  }, [loadList, refreshToken]);

  const handleInspect = async (obsId: string) => {
    setDetailLoading(true);
    setError(null);
    setReportNote(null);
    try {
      const detail = await fetchObservationDetail(obsId);
      setSelectedDetail(detail);
      try {
        const rep = await fetchReportMetadata(obsId);
        if (rep.user_notes || rep.location_name) {
          setReportNote(
            [rep.location_name ? `Location: ${rep.location_name}` : null, rep.user_notes ? `Notes: ${rep.user_notes}` : null]
              .filter(Boolean)
              .join(' | ')
          );
        }
      } catch {
        // Report metadata enrichment is optional if observation detail loaded
      }
    } catch (err) {
      setError(err instanceof EchoesApiError ? err.message : 'Unable to fetch observation detail.');
    } finally {
      setDetailLoading(false);
    }
  };

  const handleDelete = async (obsId: string) => {
    setDeletingId(obsId);
    setError(null);
    try {
      await removeObservation(obsId);
      if (selectedDetail?.observation_id === obsId) {
        setSelectedDetail(null);
      }
      onDataChanged();
      await loadList();
    } catch (err) {
      setError(err instanceof EchoesApiError ? err.message : 'Unable to delete observation.');
    } finally {
      setDeletingId(null);
    }
  };

  const handleQuickPdf = async (obsId: string) => {
    setDownloadingId(obsId);
    setError(null);
    try {
      await downloadReportPdf(obsId);
    } catch (err) {
      setError(err instanceof EchoesApiError ? err.message : 'Unable to download PDF report.');
    } finally {
      setDownloadingId(null);
    }
  };

  const total = data?.total ?? 0;
  const items: ObservationListItem[] = data?.items ?? [];
  const startRow = total === 0 ? 0 : offset + 1;
  const endRow = Math.min(offset + items.length, total);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-[#16241B]">Session Observation Log</h2>
          <p className="text-sm text-[#516256]">
            Session-scoped PostgreSQL investigation records with filtering, inspection, deletion, and PDF evidence reports.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadList()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE2D8] bg-white px-3 py-2 text-xs font-medium text-[#16241B] transition hover:bg-[#F3F6F1]"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh Log
        </button>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {/* Filter Toolbar */}
      <div className="rounded-2xl border border-[#DCE2D8] bg-white p-4 shadow-xs">
        <div className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-[#516256]">
          <Filter className="h-3.5 w-3.5 text-[#1B5E3F]" />
          Filter &amp; Sort Controls
        </div>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-6">
          <select
            aria-label="Filter by assessment"
            value={assessment}
            onChange={(e) => {
              setAssessment(e.target.value);
              setOffset(0);
            }}
            className="rounded-lg border border-[#DCE2D8] bg-[#FCFDFB] px-3 py-2 text-xs text-[#16241B]"
          >
            <option value="">All Assessments</option>
            <option value="KNOWN">KNOWN</option>
            <option value="POTENTIALLY_UNFAMILIAR">POTENTIALLY_UNFAMILIAR</option>
            <option value="AMBIGUOUS">AMBIGUOUS</option>
            <option value="NOISE">NOISE</option>
            <option value="INSUFFICIENT_EVIDENCE">INSUFFICIENT_EVIDENCE</option>
          </select>

          <select
            aria-label="Filter by modality"
            value={modality}
            onChange={(e) => {
              setModality(e.target.value);
              setOffset(0);
            }}
            className="rounded-lg border border-[#DCE2D8] bg-[#FCFDFB] px-3 py-2 text-xs text-[#16241B]"
          >
            <option value="">All Modalities</option>
            <option value="image">Image only</option>
            <option value="audio">Audio only</option>
            <option value="multimodal">Multimodal</option>
          </select>

          <select
            aria-label="Filter by priority"
            value={priority}
            onChange={(e) => {
              setPriority(e.target.value);
              setOffset(0);
            }}
            className="rounded-lg border border-[#DCE2D8] bg-[#FCFDFB] px-3 py-2 text-xs text-[#16241B]"
          >
            <option value="">All Priorities</option>
            <option value="CRITICAL">CRITICAL</option>
            <option value="HIGH">HIGH</option>
            <option value="MEDIUM">MEDIUM</option>
            <option value="LOW">LOW</option>
          </select>

          <input
            type="text"
            value={species}
            onChange={(e) => {
              setSpecies(e.target.value);
              setOffset(0);
            }}
            placeholder="Species code (e.g. asikoe2)"
            className="rounded-lg border border-[#DCE2D8] bg-[#FCFDFB] px-3 py-2 text-xs text-[#16241B]"
          />

          <select
            aria-label="Sort field"
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value)}
            className="rounded-lg border border-[#DCE2D8] bg-[#FCFDFB] px-3 py-2 text-xs text-[#16241B]"
          >
            <option value="created_at">Sort: Timestamp</option>
            <option value="confidence">Sort: Confidence</option>
            <option value="investigation_priority">Sort: Priority</option>
          </select>

          <select
            aria-label="Sort order"
            value={sortOrder}
            onChange={(e) => setSortOrder(e.target.value as 'asc' | 'desc')}
            className="rounded-lg border border-[#DCE2D8] bg-[#FCFDFB] px-3 py-2 text-xs text-[#16241B]"
          >
            <option value="desc">Descending</option>
            <option value="asc">Ascending</option>
          </select>
        </div>
      </div>

      {loading ? (
        <LoadingCard label="Loading session observations..." />
      ) : items.length === 0 ? (
        <EmptyStateCard
          title="No matching observations in this session"
          description="Submit an image or audio observation in the Investigate workbench to populate your session log."
          actionLabel="Go to Investigate"
          onAction={onGoToInvestigate}
        />
      ) : (
        <div className="overflow-hidden rounded-2xl border border-[#DCE2D8] bg-white shadow-xs">
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-[#EAEEE8] text-left text-xs">
              <thead className="bg-[#F8FAF6] text-[11px] font-semibold uppercase tracking-wide text-[#516256]">
                <tr>
                  <th className="px-4 py-3">Observation ID</th>
                  <th className="px-4 py-3">Assessment</th>
                  <th className="px-4 py-3">Candidate Species</th>
                  <th className="px-4 py-3">Modality</th>
                  <th className="px-4 py-3">Confidence</th>
                  <th className="px-4 py-3">Priority</th>
                  <th className="px-4 py-3">Location / Files</th>
                  <th className="px-4 py-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F1F4EE]">
                {items.map((item) => {
                  const heading = presentListHeading(item);
                  const confApplicable =
                    item.assessment !== 'NOISE' && item.assessment !== 'INSUFFICIENT_EVIDENCE';
                  return (
                    <tr key={item.observation_id} className="transition hover:bg-[#FAFBF9]">
                      <td className="px-4 py-3 font-mono text-[11px] text-[#16241B]">
                        <div>{item.observation_id}</div>
                        <div className="text-[10px] text-[#6B7B70]">
                          {new Date(item.created_at).toLocaleString()}
                        </div>
                        {item.is_duplicate && (
                          <span className="mt-1 inline-block rounded bg-[#FEF3C7] px-1.5 py-0.5 text-[10px] font-semibold text-[#92400E]">
                            Duplicate Reuse
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-3">
                        <AssessmentBadge assessment={item.assessment} />
                      </td>
                      <td className="px-4 py-3">
                        <div className="font-semibold text-[#16241B]">{heading.title}</div>
                        {heading.subtitle && <div className="italic text-[#516256]">{heading.subtitle}</div>}
                      </td>
                      <td className="px-4 py-3">
                        <span className="rounded bg-[#F1F5F0] px-2 py-0.5 font-medium capitalize text-[#16241B]">
                          {item.modality}
                        </span>
                      </td>
                      <td className="px-4 py-3 font-semibold text-[#16241B]">
                        {confApplicable ? `${(item.confidence * 100).toFixed(1)}%` : 'Not applicable'}
                      </td>
                      <td className="px-4 py-3">
                        <PriorityBadge priority={item.investigation_priority} />
                      </td>
                      <td className="px-4 py-3 text-[#516256]">
                        <div>{item.location_name || 'No location label'}</div>
                        <div className="max-w-[180px] truncate text-[10px] text-[#6B7B70]">
                          {[item.image_filename, item.audio_filename].filter(Boolean).join(' + ')}
                        </div>
                      </td>
                      <td className="px-4 py-3 text-right">
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => void handleInspect(item.observation_id)}
                            className="inline-flex items-center gap-1 rounded-lg border border-[#DCE2D8] bg-white px-2.5 py-1.5 font-medium text-[#16241B] hover:bg-[#F3F6F1]"
                          >
                            <Eye className="h-3.5 w-3.5 text-[#1B5E3F]" />
                            Inspect
                          </button>
                          <button
                            type="button"
                            onClick={() => void handleQuickPdf(item.observation_id)}
                            disabled={downloadingId === item.observation_id}
                            title="Download PDF Report"
                            className="inline-flex items-center gap-1 rounded-lg border border-[#DCE2D8] bg-white px-2.5 py-1.5 font-medium text-[#16241B] hover:bg-[#F3F6F1] disabled:opacity-50"
                          >
                            {downloadingId === item.observation_id ? (
                              <Loader2 className="h-3.5 w-3.5 animate-spin" />
                            ) : (
                              <Download className="h-3.5 w-3.5 text-[#1B5E3F]" />
                            )}
                            PDF
                          </button>
                          <button
                            type="button"
                            onClick={() => void handleDelete(item.observation_id)}
                            disabled={deletingId === item.observation_id}
                            title="Delete observation"
                            className="inline-flex items-center rounded-lg border border-[#FECACA] bg-[#FEF2F2] p-1.5 text-[#991B1B] hover:bg-[#FEE2E2] disabled:opacity-50"
                          >
                            {deletingId === item.observation_id ? (
                              <Loader2 className="h-3.5 w-3.5 animate-spin" />
                            ) : (
                              <Trash2 className="h-3.5 w-3.5" />
                            )}
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#EAEEE8] bg-[#FAFBF9] px-4 py-3 text-xs text-[#516256]">
            <span>
              Showing {startRow}–{endRow} of {total} observations
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={offset === 0}
                onClick={() => setOffset((prev) => Math.max(0, prev - limit))}
                className="inline-flex items-center gap-1 rounded-lg border border-[#DCE2D8] bg-white px-2.5 py-1 font-medium text-[#16241B] disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" /> Prev
              </button>
              <button
                type="button"
                disabled={offset + limit >= total}
                onClick={() => setOffset((prev) => prev + limit)}
                className="inline-flex items-center gap-1 rounded-lg border border-[#DCE2D8] bg-white px-2.5 py-1 font-medium text-[#16241B] disabled:opacity-40"
              >
                Next <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Detail Inspection Modal */}
      {(detailLoading || selectedDetail) && (
        <div className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-[#0F1A13]/45 p-4 pt-10 backdrop-blur-xs">
          <div className="relative w-full max-w-5xl rounded-2xl border border-[#DCE2D8] bg-[#F6F7F4] p-5 shadow-xl">
            <div className="mb-4 flex items-center justify-between">
              <div>
                <h3 className="text-base font-bold text-[#16241B]">Observation Evidence Inspection</h3>
                {reportNote && <p className="text-xs text-[#516256]">{reportNote}</p>}
              </div>
              <button
                type="button"
                onClick={() => setSelectedDetail(null)}
                className="inline-flex items-center gap-1 rounded-lg border border-[#DCE2D8] bg-white px-2.5 py-1.5 text-xs font-medium text-[#16241B] hover:bg-[#F3F6F1]"
              >
                <X className="h-4 w-4" /> Close
              </button>
            </div>
            {detailLoading ? (
              <LoadingCard label="Loading stored evidence breakdown..." />
            ) : (
              selectedDetail && <InvestigationDetailView result={selectedDetail} allowPdfDownload />
            )}
          </div>
        </div>
      )}
    </div>
  );
};
