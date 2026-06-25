import React, { useMemo, useRef } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { OrbitControls, Html, Line, Sphere } from '@react-three/drei'

/* ── Normalize into [-5, 5] ─────────────────────────────────── */
function normalize(points, queryPoint) {
  if (!points || points.length === 0) return { refs: [], query: null }
  const all = queryPoint ? [...points, queryPoint] : points
  const xs = all.map(p => p.x), ys = all.map(p => p.y), zs = all.map(p => p.z)
  const mn = [Math.min(...xs), Math.min(...ys), Math.min(...zs)]
  const rng = [
    (Math.max(...xs) - mn[0]) || 1,
    (Math.max(...ys) - mn[1]) || 1,
    (Math.max(...zs) - mn[2]) || 1,
  ]
  const norm = p => ({
    x: ((p.x - mn[0]) / rng[0]) * 10 - 5,
    y: ((p.y - mn[1]) / rng[1]) * 10 - 5,
    z: ((p.z - mn[2]) / rng[2]) * 10 - 5,
    type: p.type,
  })
  return {
    refs: points.map(norm),
    query: queryPoint ? norm(queryPoint) : null,
  }
}

/* ── Pulsing query marker ───────────────────────────────────── */
function PulsingMarker({ position }) {
  const meshRef = useRef()
  const lightRef = useRef()

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime()
    const s = 1 + Math.sin(t * 3) * 0.25
    if (meshRef.current) meshRef.current.scale.setScalar(s)
    if (lightRef.current) lightRef.current.intensity = 2 + Math.sin(t * 3) * 1
  })

  return (
    <group position={position}>
      <Sphere ref={meshRef} args={[0.25, 32, 32]}>
        <meshStandardMaterial
          color="#cc44ff" emissive="#aa22dd" emissiveIntensity={0.6}
          roughness={0.2} metalness={0.5} transparent opacity={0.9}
        />
      </Sphere>
      <Sphere args={[0.45, 16, 16]}>
        <meshBasicMaterial color="#aa55ff" transparent opacity={0.06} />
      </Sphere>
      <pointLight ref={lightRef} color="#aa55ff" intensity={2} distance={5} />
    </group>
  )
}

/* ── Axis + label ───────────────────────────────────────────── */
function Axis({ from, to, color, label }) {
  return (
    <group>
      <Line points={[from, to]} color={color} lineWidth={1.5} transparent opacity={0.4} />
      <Html position={to} center style={{ pointerEvents: 'none' }}>
        <div style={{
          color, fontSize: '10px', fontWeight: 700,
          fontFamily: 'JetBrains Mono, monospace',
          textShadow: `0 0 8px ${color}`, whiteSpace: 'nowrap',
        }}>
          {label}
        </div>
      </Html>
    </group>
  )
}

/* ── Scene ──────────────────────────────────────────────────── */
function ScatterScene({ referencePoints, queryPoint }) {
  const { refs, query } = useMemo(
    () => normalize(referencePoints, queryPoint),
    [referencePoints, queryPoint]
  )

  return (
    <group>
      <gridHelper args={[10, 20, '#1a1a2e', '#1a1a2e']} position={[0, -5, 0]} />
      <Axis from={[-5, 0, 0]} to={[5.8, 0, 0]} color="#ff4444" label="logP →" />
      <Axis from={[0, -5, 0]} to={[0, 5.8, 0]} color="#00ff88" label="QED ↑" />
      <Axis from={[0, 0, -5]} to={[0, 0, 5.8]} color="#4488ff" label="SAS ↗" />

      {refs.map((p, i) => (
        <Sphere key={i} args={[0.07, 6, 6]} position={[p.x, p.y, p.z]}>
          <meshBasicMaterial
            color={p.type === 'tox21' ? '#aaff44' : '#44ddff'}
            transparent opacity={0.35}
          />
        </Sphere>
      ))}

      {query && <PulsingMarker position={[query.x, query.y, query.z]} />}
    </group>
  )
}

/* ── Main Component ─────────────────────────────────────────── */
export default function ChemicalSpace3D({ referencePoints, queryPoint }) {
  const hasData = (referencePoints && referencePoints.length > 0) || queryPoint

  if (!hasData) {
    return (
      <div style={{
        width: '100%', height: '100%',
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        color: '#6a6a88', fontSize: '0.85rem',
      }}>
        No chemical space data
      </div>
    )
  }

  return (
    <>
      <Canvas
        camera={{ position: [8, 6, 8], fov: 50 }}
        style={{ width: '100%', height: '100%', borderRadius: '20px' }}
        gl={{ antialias: true, alpha: false }}
      >
        <color attach="background" args={['#050510']} />
        <ambientLight intensity={0.3} />
        <directionalLight position={[10, 10, 5]} intensity={0.6} />
        <ScatterScene referencePoints={referencePoints || []} queryPoint={queryPoint} />
        <OrbitControls enableDamping dampingFactor={0.08} />
      </Canvas>

      {/* Legend overlay */}
      <div style={{
        position: 'absolute', bottom: 12, right: 12, zIndex: 10,
        background: 'rgba(3, 3, 8, 0.8)', backdropFilter: 'blur(8px)',
        padding: '5px 10px', borderRadius: '8px',
        border: '1px solid rgba(255,255,255,0.06)',
        display: 'flex', gap: 10, fontSize: '0.6rem', fontWeight: 600, color: '#6a6a88',
      }}>
        {[
          { color: '#44ddff', label: 'ZINC' },
          { color: '#aaff44', label: 'Tox21' },
          { color: '#cc44ff', label: 'Query' },
        ].map(l => (
          <span key={l.label} style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
            <span style={{ width: 7, height: 7, borderRadius: '50%', background: l.color, display: 'inline-block' }} />
            {l.label}
          </span>
        ))}
      </div>
    </>
  )
}
