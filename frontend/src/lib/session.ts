const SESSION_STORAGE_KEY = 'echoes_session_id';

function generateSessionId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `echoes_${crypto.randomUUID().replace(/-/g, '').slice(0, 16)}`;
  }
  return `echoes_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
}

export function getOrCreateSessionId(): string {
  try {
    const existing = window.localStorage.getItem(SESSION_STORAGE_KEY);
    if (existing && existing.trim().length > 0) {
      return existing.trim();
    }
    const created = generateSessionId();
    window.localStorage.setItem(SESSION_STORAGE_KEY, created);
    return created;
  } catch {
    return generateSessionId();
  }
}

export function setSessionId(id: string): void {
  try {
    window.localStorage.setItem(SESSION_STORAGE_KEY, id);
  } catch {
    // ignore storage errors in private browsing
  }
}

export function rotateSessionId(): string {
  const next = generateSessionId();
  setSessionId(next);
  return next;
}
