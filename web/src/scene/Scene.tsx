import { Canvas } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import { ParticleField, type ParticleFieldHandle } from './ParticleField'
import type { EvaluationEvent } from '../api/types'

// Camera fov/near/far match the PoC's particles.html exactly (fov 60, near .1, far 5000).
// OrbitControls here is a minimal placeholder for steps 1-3 (verification only) -- the full
// CameraRig (auto-orbit that self-disables on drag, fly-to-selection tween) is step 4/7 scope.
export function Scene({
  particleHandleRef,
  onHover,
  onSelect,
}: {
  particleHandleRef: React.MutableRefObject<ParticleFieldHandle | null>
  onHover: (ev: EvaluationEvent | null) => void
  onSelect: (ev: EvaluationEvent) => void
}) {
  return (
    <Canvas
      camera={{ fov: 60, near: 0.1, far: 5000, position: [0, 0, 260] }}
      raycaster={{ params: { Points: { threshold: 4 } } as never }}
    >
      <OrbitControls autoRotate autoRotateSpeed={0.5} />
      <ParticleField handleRef={particleHandleRef} onHover={onHover} onSelect={onSelect} />
    </Canvas>
  )
}
