import { useRef, useState } from 'react'
import { RunPicker } from './ui/RunPicker'
import { useRunStream } from './api/useRunStream'
import { useStore } from './api/store'
import { Scene } from './scene/Scene'
import { useCandidateRecolor, type ParticleFieldHandle } from './scene/ParticleField'
import type { EvaluationEvent } from './api/types'

// Step 2 of the rewrite (see plan): ParticleField + shader ported verbatim, STILL using the old
// hash-based cluster positions (layout/hashLayout.ts) -- isolates "did the port work" from "does
// the new lineage-tree layout work" (that swap is step 3).
function App() {
  const currentRunId = useStore((s) => s.currentRunId)
  const connectionStatus = useStore((s) => s.connectionStatus)
  const run = useStore((s) => s.run)
  const candidates = useStore((s) => s.candidates)
  const generations = useStore((s) => s.generations)
  const evaluationEventCount = useStore((s) => s.evaluationEventCount)

  const particleHandleRef = useRef<ParticleFieldHandle | null>(null)
  const [hovered, setHovered] = useState<EvaluationEvent | null>(null)
  const [selected, setSelected] = useState<EvaluationEvent | null>(null)

  useRunStream(currentRunId, (events) => {
    for (const ev of events) particleHandleRef.current?.writeEvent(ev)
  })
  useCandidateRecolor(particleHandleRef)

  return (
    <div className="relative w-full h-full">
      <div className="absolute inset-0">
        <Scene particleHandleRef={particleHandleRef} onHover={setHovered} onSelect={setSelected} />
      </div>

      <div className="absolute top-2 left-2 z-10 flex items-center gap-3 font-mono text-sm text-gray-200">
        <RunPicker />
        <span className="text-gray-400">status: {connectionStatus}</span>
      </div>

      {run && (
        <div className="absolute top-10 left-2 z-10 font-mono text-xs text-gray-400 space-y-0.5">
          <div>
            run: {run.run_id} ({run.dataset_name}, model {run.model})
          </div>
          <div>candidates known: {candidates.size}</div>
          <div>generations completed: {generations.size}</div>
          <div>evaluation events seen: {evaluationEventCount}</div>
        </div>
      )}

      {hovered && (
        <div className="absolute bottom-2 left-2 z-10 font-mono text-xs bg-black/80 border border-gray-700 rounded px-2 py-1 text-gray-200">
          candidate {hovered.candidate_id} / {hovered.tic_id} / score {hovered.score ?? 'n/a'}
        </div>
      )}

      {selected && (
        <div className="absolute top-2 right-2 z-10 w-72 font-mono text-xs bg-black/90 border border-gray-700 rounded p-3 text-gray-200 space-y-1">
          <div className="font-bold text-white">
            Candidate {selected.candidate_id} / gen {selected.generation}
          </div>
          <div>star: {selected.tic_id}</div>
          <div>
            case: {selected.case_label} (seed {selected.seed})
          </div>
          <div>stage: {selected.stage}</div>
          <div>status: {selected.status ?? 'n/a'}</div>
          <div>score: {selected.score ?? 'n/a'}</div>
        </div>
      )}
    </div>
  )
}

export default App
