import {
  AdaptionEvaluationData,
  AlertItem,
  ApiEnvelope,
  ApiErrorEnvelope,
  AssessmentDistributionItem,
  BackendConnectionPhase,
  DashboardSummaryData,
  HealthData,
  InvestigationData,
  ModelInfoData,
  ModalityPrediction,
  OpenSetDecision,
  PaginatedObservationsData,
  ReadyData,
  ReportMetadataData,
  SpeciesDistributionBundle,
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
  retryAfterSec?: number;

  constructor(
    message: string,
    status: number,
    code = 'API_ERROR',
    details?: unknown,
    retryAfterSec?: number
  ) {
    super(message);
    this.name = 'EchoesApiError';
    this.status = status;
    this.code = code;
    this.details = details;
    this.retryAfterSec = retryAfterSec;
  }
}

function parseRetryAfter(resp: Response): number | undefined {
  const val = resp.headers.get('Retry-After');
  if (!val) return undefined;
  const num = Number(val);
  if (!Number.isNaN(num) && num >= 0) return num;
  const dateMs = Date.parse(val);
  if (!Number.isNaN(dateMs)) {
    return Math.max(0, Math.ceil((dateMs - Date.now()) / 1000));
  }
  return undefined;
}

function friendlyHttpErrorMessage(status: number, backendMessage?: string, retryAfterSec?: number): string {
  if (status === 400) return backendMessage || 'The uploaded request could not be processed. Check the file and try again.';
  if (status === 401) return 'Authentication is required to access this backend endpoint.';
  if (status === 403) return 'Access to this resource is forbidden by server security policy.';
  if (status === 404) return backendMessage || 'Observation not found in the current session.';
  if (status === 413) return backendMessage || 'Uploaded file exceeds the server size limit.';
  if (status === 415) return backendMessage || 'Unsupported media file format. Use JPG, PNG, WAV, OGG, or MP3.';
  if (status === 422) return backendMessage || 'Uploaded media or coordinates failed validation.';
  if (status === 429) {
    return retryAfterSec !== undefined
      ? `Too many requests. Please wait ${retryAfterSec}s before retrying.`
      : 'Rate limit exceeded. Please wait briefly before retrying.';
  }
  if (status === 502 || status === 503) {
    return 'The ECHOES analysis service is temporarily unavailable or waking up. Please retry in a moment.';
  }
  if (status === 504) {
    return 'The analysis request timed out while waiting for the backend. Try a shorter clip or retry shortly.';
  }
  if (status >= 500) {
    return 'An unexpected backend server error occurred. Please retry or check service readiness.';
  }
  return backendMessage || `Request failed with status ${status}.`;
}

function mergeAbortSignals(external?: AbortSignal, timeoutMs?: number): { signal: AbortSignal; cleanup: () => void } {
  const controller = new AbortController();
  const timer =
    timeoutMs && timeoutMs > 0
      ? window.setTimeout(() => controller.abort(new DOMException('Request timed out', 'TimeoutError')), timeoutMs)
      : undefined;

  const onExternalAbort = () => controller.abort(external?.reason);
  if (external) {
    if (external.aborted) {
      controller.abort(external.reason);
    } else {
      external.addEventListener('abort', onExternalAbort, { once: true });
    }
  }

  return {
    signal: controller.signal,
    cleanup: () => {
      if (timer !== undefined) window.clearTimeout(timer);
      if (external) external.removeEventListener('abort', onExternalAbort);
    },
  };
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new EchoesApiError('Connection attempt cancelled.', 0, 'ABORTED'));
      return;
    }
    const id = window.setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(id);
      reject(new EchoesApiError('Connection attempt cancelled.', 0, 'ABORTED'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

async function apiRequest<T>(
  path: string,
  init: RequestInit & { timeoutMs?: number; maxGetRetries?: number } = {}
): Promise<ApiEnvelope<T>> {
  if (!API_BASE_URL) {
    throw new EchoesApiError(
      'VITE_API_BASE_URL is not configured. Set VITE_API_BASE_URL to your deployed ECHOES backend URL.',
      0,
      'CONFIG_ERROR'
    );
  }

  const method = (init.method || 'GET').toUpperCase();
  const isIdempotentGet = method === 'GET';
  const maxRetries = isIdempotentGet ? (init.maxGetRetries ?? 1) : 0;
  const timeoutMs = init.timeoutMs ?? (method === 'POST' ? 95_000 : 30_000);

  let attempt = 0;
  while (true) {
    const sessionId = getOrCreateSessionId();
    const headers = new Headers(init.headers);
    headers.set('X-Echoes-Session', sessionId);
    const { signal, cleanup } = mergeAbortSignals(init.signal ?? undefined, timeoutMs);

    let resp: Response;
    try {
      resp = await fetch(`${API_BASE_URL}${path}`, {
        ...init,
        headers,
        signal,
      });
    } catch (err) {
      cleanup();
      if (init.signal?.aborted) {
        throw new EchoesApiError('Request was cancelled.', 0, 'ABORTED');
      }
      const isTimeout = err instanceof DOMException && err.name === 'TimeoutError';
      if (attempt < maxRetries) {
        attempt += 1;
        await sleep(1200 * attempt, init.signal ?? undefined);
        continue;
      }
      throw new EchoesApiError(
        isTimeout
          ? 'Request timed out waiting for the analysis engine.'
          : 'Unable to reach ECHOES backend. The analysis service may be waking up or offline.',
        isTimeout ? 504 : 0,
        isTimeout ? 'TIMEOUT_ERROR' : 'NETWORK_ERROR',
        err instanceof Error ? err.message : undefined
      );
    }
    cleanup();

    const echoedSession = resp.headers.get('X-Echoes-Session');
    if (echoedSession && echoedSession !== sessionId) {
      setSessionId(echoedSession);
    }

    const retryAfterSec = parseRetryAfter(resp);
    let body: unknown;
    try {
      body = await resp.json();
    } catch {
      if (isIdempotentGet && (resp.status === 502 || resp.status === 503 || resp.status === 504) && attempt < maxRetries) {
        attempt += 1;
        await sleep(1500 * attempt, init.signal ?? undefined);
        continue;
      }
      throw new EchoesApiError(
        friendlyHttpErrorMessage(resp.status, undefined, retryAfterSec),
        resp.status,
        'INVALID_RESPONSE',
        undefined,
        retryAfterSec
      );
    }

    if (!resp.ok || !(body as ApiEnvelope<T>).success) {
      if (isIdempotentGet && (resp.status === 502 || resp.status === 503 || resp.status === 504) && attempt < maxRetries) {
        attempt += 1;
        const waitMs = retryAfterSec ? Math.min(10_000, retryAfterSec * 1000) : 1500 * attempt;
        await sleep(waitMs, init.signal ?? undefined);
        continue;
      }
      const errEnv = body as ApiErrorEnvelope;
      const rawMsg = errEnv?.error?.message;
      const code = errEnv?.error?.code || `HTTP_${resp.status}`;
      throw new EchoesApiError(
        friendlyHttpErrorMessage(resp.status, rawMsg, retryAfterSec),
        resp.status,
        code,
        errEnv?.error?.details,
        retryAfterSec
      );
    }

    return body as ApiEnvelope<T>;
  }
}

export async function waitForBackendReady(options: {
  onStateChange: (phase: BackendConnectionPhase, detail: string) => void;
  signal?: AbortSignal;
  maxWindowMs?: number;
}): Promise<{ health: HealthData; ready: ReadyData }> {
  const maxWindowMs = options.maxWindowMs ?? 110_000;
  const startedAt = Date.now();
  const delaysMs = [1500, 3000, 5000, 8000, 12000, 15000];
  let attempt = 0;

  options.onStateChange('connecting', 'Connecting to the wildlife analysis service...');

  while (Date.now() - startedAt < maxWindowMs) {
    if (options.signal?.aborted) {
      throw new EchoesApiError('Connection cancelled.', 0, 'ABORTED');
    }

    let healthData: HealthData | null = null;
    try {
      const hEnv = await apiRequest<HealthData>('/api/health', {
        timeoutMs: 12_000,
        maxGetRetries: 0,
        signal: options.signal,
      });
      healthData = hEnv.data;
    } catch (err) {
      if (err instanceof EchoesApiError && err.code === 'ABORTED') {
        throw err;
      }
      if (err instanceof EchoesApiError && err.code === 'CONFIG_ERROR') {
        options.onStateChange('failed', err.message);
        throw err;
      }
      const elapsedSec = Math.round((Date.now() - startedAt) / 1000);
      options.onStateChange(
        'starting',
        `Service is waking up from inactivity (${elapsedSec}s elapsed)...`
      );
    }

    if (healthData) {
      options.onStateChange('verifying', 'Backend reachable; verifying model artifacts and database readiness...');
      try {
        const rEnv = await apiRequest<ReadyData>('/api/ready', {
          timeoutMs: 12_000,
          maxGetRetries: 0,
          signal: options.signal,
        });
        if (rEnv.data.ready) {
          options.onStateChange('ready', 'Wildlife analysis models and database are ready.');
          return { health: healthData, ready: rEnv.data };
        }
        options.onStateChange('verifying', 'Waiting for model preloading to finish...');
      } catch (err) {
        if (err instanceof EchoesApiError && err.code === 'ABORTED') {
          throw err;
        }
        if (err instanceof EchoesApiError && err.status >= 500) {
          options.onStateChange('temporarily_unavailable', 'Readiness check reported temporary unavailability.');
        } else {
          options.onStateChange('starting', 'Waiting for analysis service initialization...');
        }
      }
    }

    const remaining = maxWindowMs - (Date.now() - startedAt);
    if (remaining <= 0) break;
    const baseDelay = delaysMs[Math.min(attempt, delaysMs.length - 1)];
    const jitter = 0.85 + Math.random() * 0.3;
    const waitMs = Math.min(remaining, Math.round(baseDelay * jitter));
    attempt += 1;
    await sleep(waitMs, options.signal);
  }

  options.onStateChange(
    'failed',
    'The analysis service did not become ready within the cold-start window. You can retry without losing your files.'
  );
  throw new EchoesApiError(
    'Backend did not become ready within the cold-start window.',
    503,
    'COLD_START_TIMEOUT'
  );
}

export async function fetchHealth(): Promise<HealthData> {
  const res = await apiRequest<HealthData>('/api/health', { timeoutMs: 12_000 });
  return res.data;
}

export async function fetchReady(): Promise<ReadyData> {
  const res = await apiRequest<ReadyData>('/api/ready', { timeoutMs: 12_000 });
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

export async function predictImageOnly(
  file: File
): Promise<{ prediction: ModalityPrediction; open_set: OpenSetDecision }> {
  const form = new FormData();
  form.append('image', file);
  const res = await apiRequest<{ prediction: ModalityPrediction; open_set: OpenSetDecision }>('/api/predict/image', {
    method: 'POST',
    body: form,
    timeoutMs: 90_000,
  });
  return res.data;
}

export async function predictAudioOnly(
  file: File
): Promise<{ prediction: ModalityPrediction; open_set: OpenSetDecision }> {
  const form = new FormData();
  form.append('audio', file);
  const res = await apiRequest<{ prediction: ModalityPrediction; open_set: OpenSetDecision }>('/api/predict/audio', {
    method: 'POST',
    body: form,
    timeoutMs: 90_000,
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
  allowDuplicateRecord?: boolean;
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
  if (payload.allowDuplicateRecord) form.append('allow_duplicate_record', 'true');

  const res = await apiRequest<InvestigationData>('/api/investigate', {
    method: 'POST',
    body: form,
    timeoutMs: 95_000,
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

export async function fetchSpeciesDistributionBundle(): Promise<SpeciesDistributionBundle> {
  const res = await apiRequest<SpeciesDistributionBundle>('/api/dashboard/species-distribution');
  return {
    species: res.data.species || [],
    unfamiliar_references: res.data.unfamiliar_references || [],
    priority_distribution: res.data.priority_distribution || [],
  };
}

export async function fetchSpeciesDistribution(): Promise<SpeciesDistributionItem[]> {
  const bundle = await fetchSpeciesDistributionBundle();
  return bundle.species;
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

export async function fetchAdaptionEvaluation(): Promise<AdaptionEvaluationData> {
  const res = await apiRequest<AdaptionEvaluationData>('/api/adaption/evaluation');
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
  const { signal, cleanup } = mergeAbortSignals(undefined, 90_000);
  let resp: Response;
  try {
    resp = await fetch(`${API_BASE_URL}/api/reports/${encodeURIComponent(id)}/download`, {
      method: 'GET',
      headers: {
        'X-Echoes-Session': sessionId,
      },
      signal,
    });
  } catch (err) {
    cleanup();
    const isTimeout = err instanceof DOMException && err.name === 'TimeoutError';
    throw new EchoesApiError(
      isTimeout
        ? 'PDF generation timed out. You can retry downloading from Observation History.'
        : 'Unable to download PDF report because the backend could not be reached.',
      isTimeout ? 504 : 0,
      isTimeout ? 'TIMEOUT_ERROR' : 'NETWORK_ERROR'
    );
  }
  cleanup();

  if (!resp.ok) {
    let msg: string | undefined;
    try {
      const err = (await resp.json()) as ApiErrorEnvelope;
      if (err?.error?.message) msg = err.error.message;
    } catch {
      // ignore non-json error body
    }
    throw new EchoesApiError(
      friendlyHttpErrorMessage(resp.status, msg, parseRetryAfter(resp)),
      resp.status,
      `HTTP_${resp.status}`
    );
  }
  const blob = await resp.blob();
  if (!blob || blob.size === 0) {
    throw new EchoesApiError('PDF report response was empty. Please retry download.', 500, 'PDF_EMPTY');
  }
  const url = window.URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `echoes_report_${id}.pdf`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.URL.revokeObjectURL(url);
}

export async function fetchGhostSummary() {
  const res = await apiRequest<import('../types/api').GhostSummaryResponseData>('/api/ghost/summary');
  return res.data;
}

export async function fetchGhostRegionalTrends(region?: string) {
  const qs = region ? `?region=${encodeURIComponent(region)}` : '';
  const res = await apiRequest<import('../types/api').GhostRegionalTrendsData>(`/api/ghost/regional-trends${qs}`);
  return res.data;
}

export async function fetchGhostModelComparison() {
  const res = await apiRequest<import('../types/api').GhostModelComparisonData>('/api/ghost/model-comparison');
  return res.data;
}

export async function fetchGhostSpecies(partition: 'CAL' | 'BLIND' = 'CAL', region = 'ALL') {
  const qs = `?partition=${encodeURIComponent(partition)}&region=${encodeURIComponent(region)}`;
  const res = await apiRequest<{ partition: string; region: string; species: import('../types/api').GhostSpeciesRiskRow[] }>(
    `/api/ghost/species${qs}`
  );
  return res.data;
}

export async function fetchGhostAuditPlan() {
  const res = await apiRequest<import('../types/api').GhostAuditPlanData>('/api/ghost/audit-plan');
  return res.data;
}

export async function fetchGhostInsights() {
  const res = await apiRequest<{ insights: import('../types/api').GhostInsightItem[] }>('/api/ghost/insights');
  return res.data.insights;
}

export async function downloadGhostReportPdf(): Promise<void> {
  if (!API_BASE_URL) {
    throw new EchoesApiError('VITE_API_BASE_URL is not configured.', 0, 'CONFIG_ERROR');
  }
  const { signal, cleanup } = mergeAbortSignals(undefined, 90_000);
  let resp: Response;
  try {
    resp = await fetch(`${API_BASE_URL}/api/ghost/report`, { method: 'GET', signal });
  } catch (err) {
    cleanup();
    const isTimeout = err instanceof DOMException && err.name === 'TimeoutError';
    throw new EchoesApiError(
      isTimeout ? 'Ghost PDF download timed out.' : 'Unable to reach backend for Ghost PDF download.',
      isTimeout ? 504 : 0,
      isTimeout ? 'TIMEOUT_ERROR' : 'NETWORK_ERROR'
    );
  }
  cleanup();
  if (!resp.ok) {
    throw new EchoesApiError(friendlyHttpErrorMessage(resp.status), resp.status, `HTTP_${resp.status}`);
  }
  const blob = await resp.blob();
  const url = window.URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'echoes_ghost_population_scientific_report.pdf';
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.URL.revokeObjectURL(url);
}
