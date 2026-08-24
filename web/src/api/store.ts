import { create } from 'zustand'
import type { Candidate, EvaluationEvent, GenerationRecord, RunSummary, Snapshot } from './types'

// "Cold" reactive state -- everything React UI reads. Deliberately does NOT hold the
// high-frequency evaluation_events particle stream itself; that's owned by ParticleField's own
// refs/Float32Arrays (mutated outside React for perf, same as the PoC) once the 3D scene exists.
// This store only tracks a running count + the most recent event, enough for a status readout.
export type ConnectionStatus = 'idle' | 'connecting' | 'connected' | 'reconnecting'

interface State {
  runs: RunSummary[]
  currentRunId: string | null
  run: RunSummary | null
  candidates: Map<number, Candidate>
  generations: Map<number, GenerationRecord>
  selectedCandidateId: number | null
  hoveredCandidateId: number | null
  connectionStatus: ConnectionStatus
  lastStateEventId: number
  lastEvaluationEventId: number
  evaluationEventCount: number
  lastEvaluationEvent: EvaluationEvent | null

  setRuns: (runs: RunSummary[]) => void
  setCurrentRunId: (runId: string | null) => void
  seedFromSnapshot: (snapshot: Snapshot) => void
  applyCandidateState: (candidateId: number, toState: Candidate['state'], generation: number | null, stage: string | null, createdAt: string) => void
  applyGenerationComplete: (generation: number, championCandidateId: number | null, promoted: boolean | null) => void
  recordEvaluationEvents: (events: EvaluationEvent[]) => void
  setSelected: (id: number | null) => void
  setHovered: (id: number | null) => void
  setConnectionStatus: (status: ConnectionStatus) => void
  advanceCursors: (afterStateId: number, afterEvalId: number) => void
}

export const useStore = create<State>((set, get) => ({
  runs: [],
  currentRunId: null,
  run: null,
  candidates: new Map(),
  generations: new Map(),
  selectedCandidateId: null,
  hoveredCandidateId: null,
  connectionStatus: 'idle',
  lastStateEventId: 0,
  lastEvaluationEventId: 0,
  evaluationEventCount: 0,
  lastEvaluationEvent: null,

  setRuns: (runs) => set({ runs }),
  setCurrentRunId: (runId) => set({ currentRunId: runId }),

  seedFromSnapshot: (snapshot) => {
    const candidates = new Map<number, Candidate>()
    for (const c of snapshot.candidates) candidates.set(c.id, c)
    const generations = new Map<number, GenerationRecord>()
    for (const g of snapshot.generations) generations.set(g.generation, g)
    set({
      run: snapshot.run,
      candidates,
      generations,
      lastStateEventId: snapshot.last_state_event_id,
      lastEvaluationEventId: snapshot.last_evaluation_event_id,
      selectedCandidateId: null,
      hoveredCandidateId: null,
      evaluationEventCount: 0,
      lastEvaluationEvent: null,
    })
  },

  applyCandidateState: (candidateId, toState, generation, stage, createdAt) => {
    const candidates = new Map(get().candidates)
    const existing = candidates.get(candidateId)
    candidates.set(candidateId, {
      id: candidateId,
      generation: generation ?? existing?.generation ?? 0,
      parent_id: existing?.parent_id ?? null,
      state: toState,
      stage: stage ?? existing?.stage ?? null,
      created_at: existing?.created_at ?? createdAt,
      inspiration_ids: existing?.inspiration_ids ?? [],
    })
    set({ candidates })
  },

  applyGenerationComplete: (generation, championCandidateId, promoted) => {
    const generations = new Map(get().generations)
    const existing = generations.get(generation)
    generations.set(generation, {
      generation,
      champion_candidate_id: championCandidateId,
      champion_recall_score: existing?.champion_recall_score ?? null,
      promoted: promoted ? 1 : 0,
      candidates_tried: existing?.candidates_tried ?? 0,
    })
    set({ generations })
  },

  recordEvaluationEvents: (events) => {
    if (events.length === 0) return
    set({
      evaluationEventCount: get().evaluationEventCount + events.length,
      lastEvaluationEvent: events[events.length - 1],
    })
  },

  setSelected: (id) => set({ selectedCandidateId: id }),
  setHovered: (id) => set({ hoveredCandidateId: id }),
  setConnectionStatus: (status) => set({ connectionStatus: status }),
  advanceCursors: (afterStateId, afterEvalId) =>
    set({
      lastStateEventId: Math.max(get().lastStateEventId, afterStateId),
      lastEvaluationEventId: Math.max(get().lastEvaluationEventId, afterEvalId),
    }),
}))
