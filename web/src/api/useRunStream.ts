import { useEffect, useRef } from 'react'
import { getSnapshot, streamUrl } from './rest'
import { useStore } from './store'
import type { EvaluationEvent, WsMessage } from './types'

const RECONNECT_BASE_MS = 500
const RECONNECT_MAX_MS = 8000

/**
 * Owns the full WS connection lifecycle for one run: fetch snapshot -> seed store -> open WS ->
 * dispatch messages -> reconnect with exponential backoff on close. Ported from the PoC's
 * connectToRun/openStream (particles.html) with the same deliberate behavior: on every
 * reconnect, always re-fetch a fresh snapshot rather than trusting the in-memory cursor -- the
 * run may have finished or the DB may have moved on since the last message we saw.
 *
 * evaluation_events are NOT written into the zustand store beyond a running count/last-event
 * (see store.ts) -- the real per-event particle data is high-frequency and belongs in
 * ParticleField's own refs once the 3D scene exists (Step 2+). `onEvaluationEvents` is the seam
 * a later ParticleField hooks into without this file needing to know about Three.js buffers.
 */
export function useRunStream(runId: string | null, onEvaluationEvents?: (events: EvaluationEvent[]) => void) {
  const wsRef = useRef<WebSocket | null>(null)
  const reconnectDelayRef = useRef(RECONNECT_BASE_MS)
  const reconnectTimerRef = useRef<number | null>(null)
  const onEvaluationEventsRef = useRef(onEvaluationEvents)
  onEvaluationEventsRef.current = onEvaluationEvents

  useEffect(() => {
    if (!runId) return
    let cancelled = false

    async function connect() {
      if (cancelled) return
      useStore.getState().setConnectionStatus(
        reconnectDelayRef.current === RECONNECT_BASE_MS ? 'connecting' : 'reconnecting',
      )

      const snapshot = await getSnapshot(runId!)
      if (cancelled || !snapshot) return
      useStore.getState().seedFromSnapshot(snapshot)

      const ws = new WebSocket(
        streamUrl(runId!, snapshot.last_state_event_id, snapshot.last_evaluation_event_id),
      )
      wsRef.current = ws

      ws.onopen = () => {
        reconnectDelayRef.current = RECONNECT_BASE_MS
        useStore.getState().setConnectionStatus('connected')
      }

      ws.onmessage = (evt) => {
        const msg: WsMessage = JSON.parse(evt.data)
        const store = useStore.getState()
        if (msg.type === 'candidate_state') {
          store.applyCandidateState(
            msg.candidate_id,
            msg.to_state,
            msg.generation ?? null,
            msg.stage,
            msg.created_at,
          )
          if (msg.id != null) store.advanceCursors(msg.id, 0)
        } else if (msg.type === 'generation_complete') {
          store.applyGenerationComplete(msg.generation, msg.champion_candidate_id, msg.promoted)
          store.advanceCursors(msg.id, 0)
        } else if (msg.type === 'promotion_attempt') {
          store.advanceCursors(msg.id, 0)
        } else if (msg.type === 'evaluation_events') {
          store.recordEvaluationEvents(msg.events)
          if (msg.events.length) {
            store.advanceCursors(0, msg.events[msg.events.length - 1].id)
          }
          onEvaluationEventsRef.current?.(msg.events)
        }
      }

      ws.onclose = () => {
        if (cancelled) return
        useStore.getState().setConnectionStatus('reconnecting')
        reconnectTimerRef.current = window.setTimeout(connect, reconnectDelayRef.current)
        reconnectDelayRef.current = Math.min(reconnectDelayRef.current * 2, RECONNECT_MAX_MS)
      }
    }

    connect()

    return () => {
      cancelled = true
      if (reconnectTimerRef.current != null) clearTimeout(reconnectTimerRef.current)
      wsRef.current?.close()
      wsRef.current = null
      reconnectDelayRef.current = RECONNECT_BASE_MS
    }
  }, [runId])
}
