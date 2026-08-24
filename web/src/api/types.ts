// Mirrors the JSON shapes served by transitforge serve (src/transitforge/serve/{app,queries,tailer}.py).
// Hand-written against the real endpoints, not codegen'd -- small enough surface not to need it.

export interface RunSummary {
  run_id: string
  started_at: string
  finished_at: string | null
  dataset_name: string
  model: string
  generations_requested: number
  generations_run: number | null
  stop_reason: string | null
  final_champion_recall_score: number | null
}

// The 7 states evolution/state.py::effective_state can actually return -- the Legend must cover
// all of these, not just passed/rejected (that was a real gap in the PoC).
export type CandidateState =
  | 'pending'
  | 'evaluating'
  | 'rejected'
  | 'passed'
  | 'llm_invalid_output'
  | 'skipped_duplicate'
  | 'reference'

export interface Candidate {
  id: number
  generation: number
  parent_id: number | null
  state: CandidateState
  stage: string | null
  created_at: string
  // Added to serve/queries.py's SELECT alongside this rewrite -- secondary lineage cross-links,
  // rendered as faint lines, never mixed into the core parent_id tree structure.
  inspiration_ids: number[]
}

export interface GenerationRecord {
  generation: number
  champion_candidate_id: number | null
  champion_recall_score: number | null
  promoted: number // sqlite bool as 0/1
  candidates_tried: number
}

export interface Snapshot {
  run: RunSummary
  candidates: Candidate[]
  generations: GenerationRecord[]
  last_state_event_id: number
  last_evaluation_event_id: number
}

export interface EvaluationEvent {
  id: number
  candidate_id: number
  generation: number
  stage: string
  tic_id: string
  case_label: string
  seed: number
  status: string | null
  score: number | null
  created_at: string
  injected_rp_rs: number | null
  true_period_days: number | null
  recovered_period_days: number | null
  inclination_deg: number | null
  a_rs: number | null
  duration_days: number | null
}

export interface LightCurve {
  tic_id: string
  sector: number | null
  time: number[]
  flux: number[]
}

// The 4 WS message shapes tailer.py::Tailer emits (see _state_event_to_message + poll_once).
export type WsMessage =
  | {
      type: 'candidate_state'
      id?: number
      candidate_id: number
      generation?: number
      from_state: string | null
      to_state: CandidateState
      stage: string | null
      created_at: string
      synthesized?: boolean
    }
  | { type: 'evaluation_events'; events: EvaluationEvent[] }
  | {
      type: 'generation_complete'
      id: number
      generation: number
      champion_candidate_id: number | null
      promoted: boolean | null
      created_at: string
    }
  | {
      type: 'promotion_attempt'
      id: number
      generation: number
      candidate_id: number | null
      promoted: boolean
      margin: number | null
      created_at: string
    }
