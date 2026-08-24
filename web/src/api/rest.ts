import type { EvaluationEvent, LightCurve, RunSummary, Snapshot } from './types'

export async function listRuns(limit = 20): Promise<RunSummary[]> {
  const resp = await fetch(`/runs?limit=${limit}`)
  if (!resp.ok) throw new Error(`GET /runs failed: ${resp.status}`)
  return resp.json()
}

export async function getSnapshot(runId: string): Promise<Snapshot | null> {
  const resp = await fetch(`/runs/${encodeURIComponent(runId)}/snapshot`)
  if (resp.status === 404) return null
  if (!resp.ok) throw new Error(`GET snapshot failed: ${resp.status}`)
  return resp.json()
}

export async function getEvaluationEvents(candidateId: number): Promise<EvaluationEvent[]> {
  const resp = await fetch(`/candidates/${candidateId}/evaluation_events`)
  if (!resp.ok) throw new Error(`GET evaluation_events failed: ${resp.status}`)
  return resp.json()
}

export async function getLightCurve(ticId: string, sector?: number | null): Promise<LightCurve> {
  const qs = sector != null ? `?sector=${sector}` : ''
  const resp = await fetch(`/stars/${encodeURIComponent(ticId)}/light_curve${qs}`)
  if (!resp.ok) throw new Error(`GET light_curve failed: ${resp.status}`)
  return resp.json()
}

export function streamUrl(runId: string, afterStateId: number, afterEvalId: number): string {
  // In dev, Vite's proxy doesn't reliably tunnel the WS upgrade (confirmed: direct connection to
  // the backend works, proxied connection hangs with neither open/error/close firing) -- connect
  // straight to the backend instead. WebSocket isn't subject to CORS preflight the way fetch is
  // (FastAPI's default @app.websocket route doesn't validate Origin), so this is safe cross-port.
  // In production the frontend IS served by the same FastAPI app, so same-origin is correct there.
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:'
  const host = import.meta.env.DEV ? '127.0.0.1:8000' : location.host
  return (
    `${proto}//${host}/runs/${encodeURIComponent(runId)}/stream` +
    `?after_state_id=${afterStateId}&after_eval_id=${afterEvalId}`
  )
}
