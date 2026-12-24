const BASE = '' // Proxied to http://127.0.0.1:8000
const TOKEN_KEY = 'verifyurl_admin_token'

export function getStoredToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_KEY)
  } catch {
    return null
  }
}

export function setStoredToken(token: string | null): void {
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token)
    else localStorage.removeItem(TOKEN_KEY)
  } catch {
    // ignore storage errors
  }
}

function authHeaders(): Record<string, string> {
  const t = getStoredToken()
  return t ? { Authorization: `Bearer ${t}` } : {}
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...authHeaders(), ...(init?.headers || {}) },
    ...init,
  })
  const text = await res.text()
  let data: any = null
  try {
    data = text ? JSON.parse(text) : null
  } catch {
    data = { detail: text }
  }
  if (!res.ok) {
    const err: any = new Error(data?.detail || `HTTP ${res.status}`)
    err.status = res.status
    err.data = data
    throw err
  }
  return data as T
}

export const api = {
  health: () => req<{ status: string }>('/api/health'),
  login: (username: string, password: string) =>
    req<{ access_token: string; username: string; role: string; expires_at: number }>('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    }),
  me: () => req<{ authenticated: boolean; username: string; role: string }>('/api/auth/me'),

  defaults: () => req<any>('/api/config/defaults'),
  summary: () => req<any>('/api/summary'),
  latestStatus: () => req<any>('/api/status'),
  jobStatus: (id: string) => req<any>(`/api/status/${id}`),

  runPipeline: (payload: Record<string, any> = {}) =>
    req<{ job_id: string; status: string }>('/api/run-pipeline', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  datasets: () => req<{ datasets: any[] }>('/api/datasets'),
  datasetDetail: (key: string) => req<any>(`/api/datasets/${key}`),
  datasetPreview: (key: string, rows = 12) => req<any>(`/api/datasets/${key}/preview?rows=${rows}`),
  downloadDatasets: (datasets: string[]) =>
    req<{ job_id: string }>('/api/datasets/download', {
      method: 'POST',
      body: JSON.stringify({ datasets }),
    }),
  uploadDataset: async (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    const res = await fetch('/api/datasets/upload', {
      method: 'POST',
      headers: authHeaders(),
      body: fd,
    })
    const data = await res.json()
    if (!res.ok) throw new Error(data?.detail || `Upload failed (${res.status})`)
    return data
  },
  setMapping: (key: string, mapping: Record<string, any>) =>
    req<any>(`/api/datasets/${key}/mapping`, { method: 'PUT', body: JSON.stringify(mapping) }),
  deleteDataset: (key: string) => req<any>(`/api/datasets/${key}`, { method: 'DELETE' }),
  cleanDatasets: (payload: Record<string, any>) =>
    req<{ job_id: string }>('/api/preprocessing/clean', { method: 'POST', body: JSON.stringify(payload) }),
  preprocessingReport: () => req<any>('/api/preprocessing/report'),

  eda: () => req<any>('/api/eda'),
  features: () => req<any>('/api/features'),
  fss: () => req<any>('/api/fss'),
  analyzeDebias: (payload: Record<string, any>) =>
    req<any>('/api/debiasing/analyze', { method: 'POST', body: JSON.stringify(payload) }),

  crossDataset: () => req<any>('/api/cross-dataset'),
  curves: (model: string, train: string, test: string) =>
    req<any>(`/api/evaluation/curves?model=${encodeURIComponent(model)}&train=${encodeURIComponent(train)}&test=${encodeURIComponent(test)}`),
  temporal: () => req<any>('/api/evaluation/temporal'),

  shortcutAttack: () => req<any>('/api/shortcut-attack'),
  runCustomAttack: (payload: Record<string, any>) =>
    req<{ job_id: string }>('/api/robustness/run', { method: 'POST', body: JSON.stringify(payload) }),

  shap: () => req<any>('/api/shap'),
  predict: (url: string, model = 'rf') =>
    req<any>(`/api/predict?model=${encodeURIComponent(model)}`, {
      method: 'POST',
      body: JSON.stringify({ url }),
    }),

  models: () => req<any>('/api/models'),
  quickTrain: (payload: Record<string, any>) =>
    req<{ job_id: string }>('/api/models/train', { method: 'POST', body: JSON.stringify(payload) }),

  experiments: () => req<{ experiments: any[] }>('/api/experiments'),
  deleteExperiment: (id: string) => req<any>(`/api/experiments/${id}`, { method: 'DELETE' }),
  reportsList: () => req<any>('/api/reports/list'),
}

export const plotUrl = (name: string) => `/api/plots/${encodeURIComponent(name)}`
export const csvUrl = (name: string) => `/api/reports/csv/${encodeURIComponent(name)}`
