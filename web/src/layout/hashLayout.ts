// TEMPORARY (rewrite step 2 only): the PoC's original hash-based cluster placement, ported
// verbatim so the ParticleField port can be verified independent of the new lineage-tree layout
// (step 3 replaces clusterCenterFor's call sites with computeLineageLayout instead). Not meant to
// survive past step 3 -- kept isolated in its own file so removing it later is a clean deletion.

export const CLUSTER_RADIUS = 40

function mulberry32(seed: number) {
  let a = seed >>> 0
  return function () {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function hashToUnit(n: string | number): number {
  let h = 2166136261 >>> 0
  const s = String(n)
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i)
    h = Math.imul(h, 16777619)
  }
  return h >>> 0
}

const cache = new Map<number, { x: number; y: number; z: number }>()

export function clusterCenterFor(candidateId: number): { x: number; y: number; z: number } {
  let c = cache.get(candidateId)
  if (c) return c
  const rand = mulberry32(hashToUnit(candidateId))
  const u = rand()
  const v = rand()
  const r = CLUSTER_RADIUS * Math.cbrt(rand())
  const theta = 2 * Math.PI * u
  const phi = Math.acos(2 * v - 1)
  c = {
    x: r * Math.sin(phi) * Math.cos(theta),
    y: r * Math.sin(phi) * Math.sin(theta),
    z: r * Math.cos(phi),
  }
  cache.set(candidateId, c)
  return c
}

export function jitterSeedFor(candidateId: number, eventId: number): number {
  return hashToUnit(`${candidateId}:${eventId}`)
}

export { mulberry32 }
