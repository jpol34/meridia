import { useEffect, useMemo, useRef } from 'react'
import { useFrame, type ThreeEvent } from '@react-three/fiber'
import * as THREE from 'three'
import { clusterCenterFor, jitterSeedFor, mulberry32 } from '../layout/hashLayout'
import { useStore } from '../api/store'
import type { EvaluationEvent } from '../api/types'
import { vertexShader, fragmentShader } from './particleShader'

const MAX_PARTICLES = 20000
const GENERATION_SPACING = 12

function scoreToColor(score: number | null): [number, number, number] {
  // null/missing score (e.g. a crashed evaluation) reads as dim red; otherwise white-hot
  // additive glow scaled by confidence, matching Shimryn's white-on-black look server-side.
  if (score == null) return [0.6, 0.15, 0.15]
  const s = Math.max(0, Math.min(1, score))
  return [s, s, s]
}

function scoreToJitterRadius(score: number | null): number {
  // Inverse of Shimryn's defocus_radii idea, reimplemented independently here: high confidence
  // -> tight cluster around the candidate's center; low/unknown confidence -> wider scatter.
  const s = score == null ? 0 : Math.max(0, Math.min(1, score))
  return 2.0 + 10.0 * Math.pow(1 - s, 1.5)
}

/**
 * Fixed-capacity ring buffer of particles, one per real detector evaluation. Positions/colors/
 * sizes/borns are Float32Arrays mutated directly (bypassing React state) exactly like the PoC --
 * this data can arrive at high frequency and per-event re-renders would be wasteful. Exposes an
 * imperative `writeEvent`/`recolorCandidate` API via a ref so parent components (App's WS
 * dispatch) can push data in without this component needing to know about WS/store internals.
 */
export interface ParticleFieldHandle {
  writeEvent: (ev: EvaluationEvent) => void
  recolorCandidate: (candidateId: number, rgb: [number, number, number], sizeBoost: number | null) => void
}

export function ParticleField({
  handleRef,
  onHover,
  onSelect,
}: {
  handleRef: React.MutableRefObject<ParticleFieldHandle | null>
  onHover: (ev: EvaluationEvent | null) => void
  onSelect: (ev: EvaluationEvent) => void
}) {
  const geometryRef = useRef<THREE.BufferGeometry>(null)
  const materialRef = useRef<THREE.ShaderMaterial>(null)
  const clockRef = useRef(0)

  const buffers = useMemo(
    () => ({
      positions: new Float32Array(MAX_PARTICLES * 3),
      colors: new Float32Array(MAX_PARTICLES * 3),
      sizes: new Float32Array(MAX_PARTICLES),
      borns: new Float32Array(MAX_PARTICLES),
    }),
    [],
  )

  // Ring-buffer bookkeeping: write cursor, filled count (saturates at MAX_PARTICLES), which
  // candidate occupies each slot (for eviction when a slot is overwritten), the event metadata
  // behind each slot (for click/hover), and per-candidate -> occupied-slot-indices (for
  // recoloring on promotion/rejection).
  const state = useRef({
    writeCursor: 0,
    filledCount: 0,
    slotCandidateId: new Array<number | null>(MAX_PARTICLES).fill(null),
    slotMeta: new Array<EvaluationEvent | null>(MAX_PARTICLES).fill(null),
    candidateIndices: new Map<number, Set<number>>(),
  })

  function evictSlot(i: number) {
    const oldCandidate = state.current.slotCandidateId[i]
    if (oldCandidate == null) return
    const set = state.current.candidateIndices.get(oldCandidate)
    if (set) {
      set.delete(i)
      if (set.size === 0) state.current.candidateIndices.delete(oldCandidate)
    }
  }

  function writeEvent(ev: EvaluationEvent) {
    const i = state.current.writeCursor
    evictSlot(i)

    const center = clusterCenterFor(ev.candidate_id)
    const rand = mulberry32(jitterSeedFor(ev.candidate_id, ev.id))
    const jitterR = scoreToJitterRadius(ev.score)
    const jt = 2 * Math.PI * rand()
    const jp = Math.acos(2 * rand() - 1)
    const jx = jitterR * Math.sin(jp) * Math.cos(jt)
    const jy = jitterR * Math.sin(jp) * Math.sin(jt)
    const jz = jitterR * Math.cos(jp)
    const depth = (ev.generation || 0) * GENERATION_SPACING

    buffers.positions[i * 3 + 0] = center.x + jx
    buffers.positions[i * 3 + 1] = center.y + jy
    buffers.positions[i * 3 + 2] = center.z + jz - depth

    const [r, g, b] = scoreToColor(ev.score)
    buffers.colors[i * 3 + 0] = r
    buffers.colors[i * 3 + 1] = g
    buffers.colors[i * 3 + 2] = b
    buffers.sizes[i] = 3.0
    buffers.borns[i] = clockRef.current

    state.current.slotCandidateId[i] = ev.candidate_id
    state.current.slotMeta[i] = ev
    let set = state.current.candidateIndices.get(ev.candidate_id)
    if (!set) {
      set = new Set()
      state.current.candidateIndices.set(ev.candidate_id, set)
    }
    set.add(i)

    state.current.writeCursor = (state.current.writeCursor + 1) % MAX_PARTICLES
    state.current.filledCount = Math.min(state.current.filledCount + 1, MAX_PARTICLES)
  }

  function flushBatch() {
    const geom = geometryRef.current
    if (!geom) return
    geom.setDrawRange(0, state.current.filledCount)
    geom.attributes.position.needsUpdate = true
    ;(geom.attributes.aColor as THREE.BufferAttribute).needsUpdate = true
    ;(geom.attributes.aSize as THREE.BufferAttribute).needsUpdate = true
    ;(geom.attributes.aBorn as THREE.BufferAttribute).needsUpdate = true
    // THREE.Points.raycast() lazily computes geometry.boundingSphere ONCE and caches it forever --
    // as the ring buffer keeps accumulating particles well past whatever was written at that
    // first raycast, the cached sphere goes stale and click/hover silently stops hitting anything
    // outside it. Recomputing per batch (not per frame) keeps raycasting correct without paying
    // the cost every animation tick. (Real bug found + fixed this way in the PoC -- must not
    // regress via a "cleaner" r3f pattern that skips it.)
    geom.computeBoundingSphere()
  }

  function recolorCandidate(candidateId: number, rgb: [number, number, number], sizeBoost: number | null) {
    const set = state.current.candidateIndices.get(candidateId)
    if (!set) return
    for (const i of set) {
      buffers.colors[i * 3 + 0] = rgb[0]
      buffers.colors[i * 3 + 1] = rgb[1]
      buffers.colors[i * 3 + 2] = rgb[2]
      if (sizeBoost != null) buffers.sizes[i] = sizeBoost
      buffers.borns[i] = clockRef.current // re-trigger birth flash so the change is visible
    }
    flushBatch()
  }

  useEffect(() => {
    handleRef.current = {
      writeEvent: (ev) => {
        writeEvent(ev)
        flushBatch()
      },
      recolorCandidate,
    }
    return () => {
      handleRef.current = null
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useFrame((_, delta) => {
    clockRef.current += delta
    if (materialRef.current) materialRef.current.uniforms.uTime.value = clockRef.current
  })

  function resolveEventAt(e: ThreeEvent<PointerEvent | MouseEvent>): EvaluationEvent | null {
    const idx = e.index
    if (idx == null) return null
    return state.current.slotMeta[idx] ?? null
  }

  return (
    <points
      onPointerOver={(e) => {
        e.stopPropagation()
        const ev = resolveEventAt(e)
        onHover(ev)
      }}
      onPointerOut={() => onHover(null)}
      onClick={(e) => {
        e.stopPropagation()
        const ev = resolveEventAt(e)
        console.log('click fired, index=', e.index, 'resolved=', !!ev)
        if (ev) onSelect(ev)
      }}
    >
      <bufferGeometry ref={geometryRef}>
        <bufferAttribute attach="attributes-position" args={[buffers.positions, 3]} usage={THREE.DynamicDrawUsage} />
        <bufferAttribute attach="attributes-aColor" args={[buffers.colors, 3]} usage={THREE.DynamicDrawUsage} />
        <bufferAttribute attach="attributes-aSize" args={[buffers.sizes, 1]} usage={THREE.DynamicDrawUsage} />
        <bufferAttribute attach="attributes-aBorn" args={[buffers.borns, 1]} usage={THREE.DynamicDrawUsage} />
      </bufferGeometry>
      <shaderMaterial
        ref={materialRef}
        uniforms={{ uTime: { value: 0 } }}
        vertexShader={vertexShader}
        fragmentShader={fragmentShader}
        blending={THREE.AdditiveBlending}
        depthWrite={false}
        transparent
      />
    </points>
  )
}

// Re-export so App's candidate-state-driven recolor pass can subscribe to store transitions
// without ParticleField needing to know about WS/store internals itself.
export function useCandidateRecolor(handleRef: React.MutableRefObject<ParticleFieldHandle | null>) {
  const recoloredRef = useRef(new Set<number>())
  useEffect(
    () =>
      useStore.subscribe((s, prev) => {
        if (s.candidates === prev.candidates) return
        const handle = handleRef.current
        if (!handle) return
        for (const [id, c] of s.candidates) {
          if (recoloredRef.current.has(id)) continue
          if (c.state === 'passed') {
            handle.recolorCandidate(id, [1.0, 1.0, 1.0], 5.0)
            recoloredRef.current.add(id)
          } else if (c.state === 'rejected') {
            handle.recolorCandidate(id, [0.5, 0.1, 0.1], null)
            recoloredRef.current.add(id)
          }
        }
      }),
    [handleRef],
  )
}
