import { useEffect } from 'react'
import { listRuns } from '../api/rest'
import { useStore } from '../api/store'

export function RunPicker() {
  const runs = useStore((s) => s.runs)
  const currentRunId = useStore((s) => s.currentRunId)
  const setRuns = useStore((s) => s.setRuns)
  const setCurrentRunId = useStore((s) => s.setCurrentRunId)

  useEffect(() => {
    listRuns(20).then(setRuns).catch(console.error)
  }, [setRuns])

  return (
    <select
      className="bg-black/80 text-gray-200 border border-gray-700 rounded px-2 py-1 text-sm font-mono"
      value={currentRunId ?? ''}
      onChange={(e) => setCurrentRunId(e.target.value || null)}
    >
      <option value="">-- select a run --</option>
      {runs.map((r) => (
        <option key={r.run_id} value={r.run_id}>
          {r.run_id} ({r.dataset_name}, gen {r.generations_run ?? '?'})
        </option>
      ))}
    </select>
  )
}
