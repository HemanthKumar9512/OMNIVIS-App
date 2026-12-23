/**
 * OMNIVIS — backend location
 * Same origin by default. For split deployments (e.g. frontend on Vercel, backend
 * elsewhere) set VITE_BACKEND_URL at build time to the backend's http(s):// or ws(s):// URL.
 */
const RAW = ((import.meta.env.VITE_BACKEND_URL as string | undefined) || '').trim().replace(/\/+$/, '')

export const HTTP_BASE = RAW ? RAW.replace(/^ws(s?):\/\//, 'http$1://') : ''
export const WS_BASE = RAW
  ? RAW.replace(/^http(s?):\/\//, 'ws$1://')
  : `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}`

export const apiUrl = (path: string) => `${HTTP_BASE}${path}`

/** fetch() for the API; skips ngrok's browser interstitial on tunnelled backends. */
export function apiFetch(path: string, init: RequestInit = {}) {
  const headers = new Headers(init.headers)
  if (HTTP_BASE.includes('ngrok')) headers.set('ngrok-skip-browser-warning', '1')
  return fetch(apiUrl(path), { ...init, headers })
}
