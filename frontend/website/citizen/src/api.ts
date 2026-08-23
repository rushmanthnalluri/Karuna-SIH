// Accept either a backend origin (http://localhost:8081) or a full API base
// (http://localhost:8081/api) from VITE_API_URL.
const RAW_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8081';

const normalizeApiBase = (value: string) => {
  const trimmed = value.replace(/\/+$/, '');
  return trimmed.endsWith('/api') ? trimmed : `${trimmed}/api`;
};

export const BASE = normalizeApiBase(RAW_BASE);

export const REALTIME_URL = (() => {
  try {
    const url = new URL(BASE);
    url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
    url.pathname = url.pathname.replace(/\/api\/?$/, '').replace(/\/$/, '') + '/ws';
    return url.toString();
  } catch {
    return '';
  }
})();

function authHeaders(): Record<string, string> {
  const t = localStorage.getItem('token');
  return t ? { Authorization: `Bearer ${t}`, 'Content-Type': 'application/json' } : { 'Content-Type': 'application/json' };
}

// ─── Refresh Token Auth ──────────────────────────────────────────────────

export const refreshAuth = async (): Promise<void> => {
  const refreshToken = localStorage.getItem('refreshToken');
  if (!refreshToken) throw new Error('No refresh token');
  const res = await fetch(`${BASE}/auth/refresh`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ refreshToken }),
  });
  if (!res.ok) throw new Error('Refresh failed');
  const data = await res.json();
  if (data.token) localStorage.setItem('token', data.token);
  if (data.refreshToken) localStorage.setItem('refreshToken', data.refreshToken);
};

export const logout = async (): Promise<void> => {
  try {
    await fetch(`${BASE}/auth/logout`, {
      method: 'POST',
      headers: authHeaders(),
    });
  } catch {
    // best-effort — ignore network errors
  } finally {
    localStorage.removeItem('token');
    localStorage.removeItem('user');
    localStorage.removeItem('refreshToken');
  }
};

// ─── Core fetch helper ───────────────────────────────────────────────────

let _isRefreshing = false;

async function handle(res: Response, retryFn?: () => Promise<Response>): Promise<any> {
  if (res.status === 401 && retryFn && !_isRefreshing) {
    _isRefreshing = true;
    try {
      await refreshAuth();
      _isRefreshing = false;
      const retried = await retryFn();
      return handle(retried);
    } catch {
      _isRefreshing = false;
      localStorage.removeItem('token');
      localStorage.removeItem('user');
      localStorage.removeItem('refreshToken');
      throw new Error('Session expired. Please log in again.');
    }
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({ message: res.statusText }));
    throw new Error(body.message || 'Request failed');
  }
  if (res.status === 204) return null;
  const text = await res.text();
  return text ? JSON.parse(text) : null;
}

// ─── WebSocket subscriptions ─────────────────────────────────────────────

export const subscribeToCaseUpdates = (onUpdate: () => void) => {
  if (!REALTIME_URL) return () => {};
  let stopped = false;
  let retry = 0;
  let socket: WebSocket | null = null;

  const connect = () => {
    if (stopped) return;
    socket = new WebSocket(REALTIME_URL);
    socket.onopen = () => { retry = 0; };
    socket.onmessage = () => onUpdate();
    socket.onclose = () => {
      if (stopped) return;
      const delay = Math.min(10000, 500 * 2 ** retry);
      retry += 1;
      window.setTimeout(connect, delay);
    };
    socket.onerror = () => socket?.close();
  };

  connect();
  return () => {
    stopped = true;
    socket?.close();
  };
};

// ─── Auth ────────────────────────────────────────────────────────────────

export const login = (email: string, password: string, role?: string) => {
  const fn = () => fetch(`${BASE}/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password, role }),
  });
  return fn().then((res) => handle(res, fn));
};

export const register = (data: {
  name: string; email: string; password: string; role?: string; phone?: string; ngoName?: string;
}) => {
  const fn = () => fetch(`${BASE}/auth/register`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
  return fn().then((res) => handle(res, fn));
};

export const aiTriage = (data: {
  imageDataUrl: string;
  description?: string;
  species?: string;
  locationLabel?: string;
}) => {
  const fn = () => fetch(`${BASE}/ai/triage`, {
    method: 'POST',
    headers: authHeaders(),
    body: JSON.stringify(data),
  });
  return fn().then((res) => handle(res, fn));
};

// ─── Cases ───────────────────────────────────────────────────────────────

export const getCases = () => {
  const fn = () => fetch(`${BASE}/cases`, { headers: authHeaders() });
  return fn().then((res) => handle(res, fn));
};

export const getOpenCases = () => {
  const fn = () => fetch(`${BASE}/cases/open`, { headers: authHeaders() });
  return fn().then((res) => handle(res, fn));
};

export const getMyCases = () => {
  const fn = () => fetch(`${BASE}/cases/my`, { headers: authHeaders() });
  return fn().then((res) => handle(res, fn));
};

export const getCase = (id: number) => {
  const fn = () => fetch(`${BASE}/cases/${id}`, { headers: authHeaders() });
  return fn().then((res) => handle(res, fn));
};

export const createCase = (data: any) => {
  const fn = () => fetch(`${BASE}/cases`, {
    method: 'POST',
    headers: authHeaders(),
    body: JSON.stringify(data),
  });
  return fn().then((res) => handle(res, fn));
};

// ─── Donations ───────────────────────────────────────────────────────────

export const getDonations = () => {
  const fn = () => fetch(`${BASE}/donations`, { headers: authHeaders() });
  return fn().then((res) => handle(res, fn));
};

export const getDonationsForCase = (caseId: number) => {
  const fn = () => fetch(`${BASE}/donations/case/${caseId}`, { headers: authHeaders() });
  return fn().then((res) => handle(res, fn));
};

export const donate = (caseId: number, data: { donorName: string; amountInr: number; message?: string }) => {
  const fn = () => fetch(`${BASE}/donations/case/${caseId}`, {
    method: 'POST',
    headers: authHeaders(),
    body: JSON.stringify(data),
  });
  return fn().then((res) => handle(res, fn));
};

// ─── Adoptions ───────────────────────────────────────────────────────────

export const getAdoptionsForCase = (caseId: number) => {
  const fn = () => fetch(`${BASE}/adoptions/case/${caseId}`, { headers: authHeaders() });
  return fn().then((res) => handle(res, fn));
};

export const applyForAdoption = (caseId: number, data: { applicantName: string; contact: string; reason: string }) => {
  const fn = () => fetch(`${BASE}/adoptions/case/${caseId}/apply`, {
    method: 'POST',
    headers: authHeaders(),
    body: JSON.stringify(data),
  });
  return fn().then((res) => handle(res, fn));
};
