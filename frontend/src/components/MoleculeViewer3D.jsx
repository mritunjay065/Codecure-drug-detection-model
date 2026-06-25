import React, { useMemo } from 'react'
import { Canvas } from '@react-three/fiber'
import { OrbitControls, Sphere } from '@react-three/drei'
import * as THREE from 'three'

/* ── CPK color map ──────────────────────────────────────────── */
const CPK = {
  C: '#666666', N: '#3344ff', O: '#ff2233', S: '#ffdd22',
  F: '#22ff44', Cl: '#22ff44', Br: '#22ff44', H: '#ffffff',
  P: '#ff8800', I: '#9400d3',
}

const getColor = el => CPK[el] || '#ff69b4'
const getRadius = el => el === 'H' ? 0.2 : 0.35

/* ── Cylinder between two points ────────────────────────────── */
function Bond3D({ start, end, radius = 0.06, color = '#334' }) {
  const { position, quaternion, length } = useMemo(() => {
    const s = new THREE.Vector3(...start)
    const e = new THREE.Vector3(...end)
    const mid = new THREE.Vector3().addVectors(s, e).multiplyScalar(0.5)
    const dir = new THREE.Vector3().subVectors(e, s)
    const len = dir.length()
    dir.normalize()
    const q = new THREE.Quaternion()
    q.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir)
    return { position: [mid.x, mid.y, mid.z], quaternion: q, length: len }
  }, [start, end])

  return (
    <mesh position={position} quaternion={quaternion}>
      <cylinderGeometry args={[radius, radius, length, 8]} />
      <meshStandardMaterial color={color} roughness={0.5} metalness={0.3} />
    </mesh>
  )
}

/* ── Multi-order bond renderer ──────────────────────────────── */
function BondGroup({ startPos, endPos, order = 1 }) {
  if (order <= 1) return <Bond3D start={startPos} end={endPos} />

  const s = new THREE.Vector3(...startPos)
  const e = new THREE.Vector3(...endPos)
  const dir = new THREE.Vector3().subVectors(e, s).normalize()
  const up = Math.abs(dir.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0)
  const perp = new THREE.Vector3().crossVectors(dir, up).normalize()
  const offset = 0.07

  return <>
    {Array.from({ length: Math.min(order, 3) }, (_, i) => {
      const shift = (i - (order - 1) / 2) * offset
      const o = perp.clone().multiplyScalar(shift)
      return (
        <Bond3D
          key={i}
          start={[s.x + o.x, s.y + o.y, s.z + o.z]}
          end={[e.x + o.x, e.y + o.y, e.z + o.z]}
          radius={0.04}
        />
      )
    })}
  </>
}

/* ── Scene ──────────────────────────────────────────────────── */
function Scene({ conformer }) {
  const { atoms, bonds } = conformer

  const centroid = useMemo(() => {
    const cx = atoms.reduce((s, a) => s + a.x, 0) / atoms.length
    const cy = atoms.reduce((s, a) => s + a.y, 0) / atoms.length
    const cz = atoms.reduce((s, a) => s + a.z, 0) / atoms.length
    return [cx, cy, cz]
  }, [atoms])

  const centered = useMemo(() =>
    atoms.map(a => ({
      ...a,
      x: a.x - centroid[0],
      y: a.y - centroid[1],
      z: a.z - centroid[2],
    })),
    [atoms, centroid]
  )

  return (
    <group>
      {centered.map((atom, i) => (
        <Sphere key={`a${i}`} args={[getRadius(atom.element), 24, 24]} position={[atom.x, atom.y, atom.z]}>
          <meshStandardMaterial
            color={getColor(atom.element)}
            roughness={0.3}
            metalness={0.2}
            emissive={getColor(atom.element)}
            emissiveIntensity={0.1}
          />
        </Sphere>
      ))}

      {bonds && bonds.map((bond, i) => {
        const a1 = centered[bond.start]
        const a2 = centered[bond.end]
        if (!a1 || !a2) return null
        return (
          <BondGroup
            key={`b${i}`}
            startPos={[a1.x, a1.y, a1.z]}
            endPos={[a2.x, a2.y, a2.z]}
            order={bond.order || 1}
          />
        )
      })}
    </group>
  )
}

/* ── Main Component ─────────────────────────────────────────── */
export default function MoleculeViewer3D({ conformer }) {
  if (!conformer || !conformer.atoms || conformer.atoms.length === 0) {
    return (
      <div style={{
        width: '100%', height: '100%',
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        color: '#6a6a88', fontSize: '0.85rem',
      }}>
        No conformer data
      </div>
    )
  }

  return (
    <Canvas
      camera={{ position: [0, 0, 10], fov: 50 }}
      style={{ width: '100%', height: '100%', borderRadius: '20px' }}
      gl={{ antialias: true, alpha: false }}
    >
      <color attach="background" args={['#050510']} />
      <ambientLight intensity={0.5} />
      <pointLight position={[10, 10, 10]} intensity={1} />
      <pointLight position={[-10, -5, -10]} intensity={0.4} color="#4488ff" />
      <pointLight position={[0, 10, -5]} intensity={0.3} color="#00ff88" />
      <Scene conformer={conformer} />
      <OrbitControls autoRotate autoRotateSpeed={1.5} enableDamping dampingFactor={0.08} />
    </Canvas>
  )
}
