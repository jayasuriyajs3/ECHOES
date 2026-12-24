import {
  AlertItem,
  ApiEnvelope,
  ApiErrorEnvelope,
  AssessmentDistributionItem,
  DashboardSummaryData,
  HealthData,
  InvestigationData,
  ModelInfoData,
  ModalityPrediction,
  OpenSetDecision,
  PaginatedObservationsData,
  ReadyData,
  ReportMetadataData,
  SpeciesDistributionItem,
  SpeciesResponseData,
  TimelineItem,
  UnfamiliarCluster,
} from '../types/api';
import { getOrCreateSessionId, setSessionId } from './session';

const RAW_API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '').trim();
export const API_BASE_URL = (
  RAW_API_BASE_URL || (import.meta.env.DEV ? 'http://127.0.0.1:7860' : '')
).replace(/\/+$/, '');

export class EchoesApiError extends Error {
  status: number;
  code: string;
  details?: unknown;

  constructor(message: string, status: number, code = 'API_ERROR', details?: unknown) {
    super(message);
    this.name = 'EchoesApiError';
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

async function apiRequest<T>(path: string, init: RequestInit = {}): Promise<ApiEnvelope<T>> {
  if (!API_BASE_URL) {
    throw new EchoesApiError(
      'VITE_API_BASE_URL is not configured. Set VITE_API_BASE_URL to your deployed ECHOES backend URL.',
      0,
      'CONFIG_ERROR'
    );
  }
  const sessionId = getOrCreateSessionId();
  const headers = new Headers(init.headers);
  headers.set('X-Echoes-Session', sessionId);

  let resp: Response;
  try {
    resp = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers,
    });
  } catch (err) {
    throw new EchoesApiError(
      `Unable to reach ECHOES backend at ${API_BASE_URL}. Check that FastAPI is running.`,
      0,
      'NETWORK_ERROR',
      err instanceof Error ? err.message : undefined
    );
  }

  const echoedSession = resp.headers.get('X-Echoes-Session');
  if (echoedSession && echoedSession !== sessionId) {
    setSessionId(echoedSession);
  }

  let body: unknown;
  try {
    body = await resp.json();
  } catch {
    throw new EchoesApiError(`Unexpected non-JSON response (${resp.status})`, resp.status, 'INVALID_RESPONSE');
  }

  if (!resp.ok || !(body as ApiEnvelope<T>).success) {
    const errEnv = body as ApiErrorEnvelope;
    const msg = errEnv?.error?.message || `Request failed with status ${resp.status}`;
    const code = errEnv?.error?.code || `HTTP_${resp.status}`;
    throw new EchoesApiError(msg, resp.status, code, errEnv?.error?.details);
  }

  return body as ApiEnvelope<T>;
}

export async function fetchHealth(): Promise<HealthData> {
  const res = await apiRequest<HealthData>('/api/health');
  return res.data;
}

export async function fetchReady(): Promise<ReadyData> {
  const res = await apiRequest<ReadyData>('/api/ready');
  return res.data;
}

export async function fetchModelInfo(): Promise<ModelInfoData> {
  const res = await apiRequest<ModelInfoData>('/api/model-info');
  return res.data;
}

export async function fetchSpecies(): Promise<SpeciesResponseData> {
  const res = await apiRequest<SpeciesResponseData>('/api/species');
  return res.data;
}

export async function predictImageOnly(file: File): Promise<{ prediction: ModalityPrediction; open_set: OpenSetDecision }> {
  const form = new FormData();
  form.append('image', file);
  const res = await apiRequest<{ prediction: ModalityPrediction; open_set: OpenSetDecision }>('/api/predict/image', {
    method: 'POST',
    body: form,
  });
  return res.data;
}

export async function predictAudioOnly(file: File): Promise<{ prediction: ModalityPrediction; open_set: OpenSetDecision }> {
  const form = new FormData();
  form.append('audio', file);
  const res = await apiRequest<{ prediction: ModalityPrediction; open_set: OpenSetDecision }>('/api/predict/audio', {
    method: 'POST',
    body: form,
  });
  return res.data;
}

export interface InvestigatePayload {
  imageFile?: File | null;
  audioFile?: File | null;
  latitude?: string;
  longitude?: string;
  observationTimestamp?: string;
  locationName?: string;
  userNotes?: string;
}

export async function submitInvestigation(payload: InvestigatePayload): Promise<InvestigationData> {
  const form = new FormData();
  if (payload.imageFile) form.append('image', payload.imageFile);
  if (payload.audioFile) form.append('audio', payload.audioFile);
  if (payload.latitude?.trim()) form.append('latitude', payload.latitude.trim());
  if (payload.longitude?.trim()) form.append('longitude', payload.longitude.trim());
  if (payload.observationTimestamp?.trim()) {
    form.append('observation_timestamp', payload.observationTimestamp.trim());
  }
  if (payload.locationName?.trim()) form.append('location_name', payload.locationName.trim());
  if (payload.userNotes?.trim()) form.append('user_notes', payload.userNotes.trim());

  const res = await apiRequest<InvestigationData>('/api/investigate', {
    method: 'POST',
    body: form,
  });
  return res.data;
}

export interface ObservationQueryParams {
  assessment?: string;
  species?: string;
  modality?: string;
  priority?: string;
  sort_by?: string;
  sort_order?: 'asc' | 'desc';
  limit?: number;
  offset?: number;
}

export async function fetchObservations(params: ObservationQueryParams = {}): Promise<PaginatedObservationsData> {
  const qs = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && String(v).trim() !== '') {
      qs.set(k, String(v));
    }
  });
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  const res = await apiRequest<PaginatedObservationsData>(`/api/observations${suffix}`);
  return res.data;
}

export async function fetchObservationDetail(id: string): Promise<InvestigationData> {
  const res = await apiRequest<InvestigationData>(`/api/observations/${encodeURIComponent(id)}`);
  return res.data;
}

export async function removeObservation(id: string): Promise<{ deleted: boolean; observation_id: string }> {
  const res = await apiRequest<{ deleted: boolean; observation_id: string }>(
    `/api/observations/${encodeURIComponent(id)}`,
    { method: 'DELETE' }
  );
  return res.data;
}

export async function fetchDashboardSummary(): Promise<DashboardSummaryData> {
  const res = await apiRequest<DashboardSummaryData>('/api/dashboard/summary');
  return res.data;
}

export async function fetchSpeciesDistribution(): Promise<SpeciesDistributionItem[]> {
  const res = await apiRequest<{ species: SpeciesDistributionItem[] }>('/api/dashboard/species-distribution');
  return res.data.species;
}

export async function fetchAssessmentDistribution(): Promise<AssessmentDistributionItem[]> {
  const res = await apiRequest<{ assessments: AssessmentDistributionItem[] }>(
    '/api/dashboard/assessment-distribution'
  );
  return res.data.assessments;
}

export async function fetchTimeline(): Promise<TimelineItem[]> {
  const res = await apiRequest<{ timeline: TimelineItem[] }>('/api/dashboard/timeline');
  return res.data.timeline;
}

export async function fetchUnfamiliarClusters(): Promise<{
  total_clusters: number;
  recurring_clusters: number;
  clusters: UnfamiliarCluster[];
}> {
  const res = await apiRequest<{
    total_clusters: number;
    recurring_clusters: number;
    clusters: UnfamiliarCluster[];
  }>('/api/unfamiliar/clusters');
  return res.data;
}

export async function fetchAlerts(priority?: string): Promise<{ total_alerts: number; alerts: AlertItem[] }> {
  const qs = priority ? `?priority=${encodeURIComponent(priority)}` : '';
  const res = await apiRequest<{ total_alerts: number; alerts: AlertItem[] }>(`/api/alerts${qs}`);
  return res.data;
}

export async function fetchReportMetadata(id: string): Promise<ReportMetadataData> {
  const res = await apiRequest<ReportMetadataData>(`/api/reports/${encodeURIComponent(id)}`);
  return res.data;
}

export async function downloadReportPdf(id: string): Promise<void> {
  if (!API_BASE_URL) {
    throw new EchoesApiError(
      'VITE_API_BASE_URL is not configured. Set VITE_API_BASE_URL to your deployed ECHOES backend URL.',
      0,
      'CONFIG_ERROR'
    );
  }
  const sessionId = getOrCreateSessionId();
  const resp = await fetch(`${API_BASE_URL}/api/reports/${encodeURIComponent(id)}/download`, {
    method: 'GET',
    headers: {
      'X-Echoes-Session': sessionId,
    },
  });
  if (!resp.ok) {
    let msg = `PDF download failed (${resp.status})`;
    try {
      const err = (await resp.json()) as ApiErrorEnvelope;
      if (err?.error?.message) msg = err.error.message;
    } catch {
      // ignore non-json error body
    }
    throw new EchoesApiError(msg, resp.status, `HTTP_${resp.status}`);
  }
  const blob = await resp.blob();
  const url = window.URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `echoes_report_${id}.pdf`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.URL.revokeObjectURL(url);
}
