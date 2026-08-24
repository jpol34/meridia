import { RunPicker } from './ui/RunPicker'
import { useRunStream } from './api/useRunStream'
import { useStore } from './api/store'

// Step 1 of the rewrite (see plan): scaffolding + data layer only, no 3D scene yet -- verifies
// the WS/snapshot/reconnect/cursor logic works in isolation before rendering complexity is added.
function App() {
  const currentRunId = useStore((s) => s.currentRunId)
  const connectionStatus = useStore((s) => s.connectionStatus)
  const run = useStore((s) => s.run)
  const candidates = useStore((s) => s.candidates)
  const generations = useStore((s) => s.generations)
  const evaluationEventCount = useStore((s) => s.evaluationEventCount)
  const lastEvaluationEvent = useStore((s) => s.lastEvaluationEvent)

  useRunStream(currentRunId)

  return (
    <div className="p-4 font-mono text-sm text-gray-200">
      <div className="flex items-center gap-3 mb-4">
        <RunPicker />
        <span className="text-gray-400">status: {connectionStatus}</span>
      </div>

      {run && (
        <div className="space-y-1">
          <div>
            run: {run.run_id} ({run.dataset_name}, model {run.model})
          </div>
          <div>candidates known: {candidates.size}</div>
          <div>generations completed: {generations.size}</div>
          <div>evaluation events seen: {evaluationEventCount}</div>
          {lastEvaluationEvent && (
            <div className="text-gray-400">
              last: candidate {lastEvaluationEvent.candidate_id} / {lastEvaluationEvent.tic_id} /{' '}
              {lastEvaluationEvent.case_label} / score {lastEvaluationEvent.score ?? 'n/a'}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default App
