import React, { useRef, useMemo } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'

/* ── DNA Helix particles ───────────────────────────────────── */
function DNAHelix({ count = 120, radius = 4, height = 16 }) {
  const ref = useRef()
  const particles = useMemo(() => {
    const pts = []
    for (let i = 0; i < count; i++) {
      const t = (i / count) * Math.PI * 6
      const y = (i / count) * height - height / 2
      // Strand A
      pts.push({
        x: Math.cos(t) * radius,
        y,
        z: Math.sin(t) * radius,
        strand: 0,
        phase: t,
      })
      // Strand B (offset by PI)
      pts.push({
        x: Math.cos(t + Math.PI) * radius,
        y,
        z: Math.sin(t + Math.PI) * radius,
        strand: 1,
        phase: t,
      })
    }
    return pts
  }, [count, radius, height])

  const positions = useMemo(() => {
    const arr = new Float32Array(particles.length * 3)
    particles.forEach((p, i) => {
      arr[i * 3] = p.x
      arr[i * 3 + 1] = p.y
      arr[i * 3 + 2] = p.z
    })
    return arr
  }, [particles])

  const colors = useMemo(() => {
    const arr = new Float32Array(particles.length * 3)
    const c1 = new THREE.Color('#00ff88')
    const c2 = new THREE.Color('#4488ff')
    particles.forEach((p, i) => {
      const c = p.strand === 0 ? c1 : c2
      arr[i * 3] = c.r
      arr[i * 3 + 1] = c.g
      arr[i * 3 + 2] = c.b
    })
    return arr
  }, [particles])

  useFrame(({ clock }) => {
    if (!ref.current) return
    ref.current.rotation.y = clock.getElapsedTime() * 0.08
    const posAttr = ref.current.geometry.attributes.position
    const t = clock.getElapsedTime()
    particles.forEach((p, i) => {
      const wave = Math.sin(p.phase + t * 0.5) * 0.3
      posAttr.array[i * 3] = p.x + wave
      posAttr.array[i * 3 + 2] = p.z + wave
    })
    posAttr.needsUpdate = true
  })

  return (
    <points ref={ref}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" count={particles.length} array={positions} itemSize={3} />
        <bufferAttribute attach="attributes-color" count={particles.length} array={colors} itemSize={3} />
      </bufferGeometry>
      <pointsMaterial size={0.12} vertexColors transparent opacity={0.7} sizeAttenuation />
    </points>
  )
}

/* ── Ambient floating particles ────────────────────────────── */
function FloatingParticles({ count = 500 }) {
  const ref = useRef()

  const { positions, velocities, sizes } = useMemo(() => {
    const pos = new Float32Array(count * 3)
    const vel = new Float32Array(count * 3)
    const sz = new Float32Array(count)
    for (let i = 0; i < count; i++) {
      pos[i * 3] = (Math.random() - 0.5) * 40
      pos[i * 3 + 1] = (Math.random() - 0.5) * 40
      pos[i * 3 + 2] = (Math.random() - 0.5) * 40
      vel[i * 3] = (Math.random() - 0.5) * 0.005
      vel[i * 3 + 1] = (Math.random() - 0.5) * 0.005
      vel[i * 3 + 2] = (Math.random() - 0.5) * 0.005
      sz[i] = Math.random() * 0.06 + 0.02
    }
    return { positions: pos, velocities: vel, sizes: sz }
  }, [count])

  useFrame(() => {
    if (!ref.current) return
    const posAttr = ref.current.geometry.attributes.position
    for (let i = 0; i < count; i++) {
      posAttr.array[i * 3] += velocities[i * 3]
      posAttr.array[i * 3 + 1] += velocities[i * 3 + 1]
      posAttr.array[i * 3 + 2] += velocities[i * 3 + 2]
      // Wrap around
      for (let j = 0; j < 3; j++) {
        if (posAttr.array[i * 3 + j] > 20) posAttr.array[i * 3 + j] = -20
        if (posAttr.array[i * 3 + j] < -20) posAttr.array[i * 3 + j] = 20
      }
    }
    posAttr.needsUpdate = true
  })

  return (
    <points ref={ref}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" count={count} array={positions} itemSize={3} />
      </bufferGeometry>
      <pointsMaterial size={0.05} color="#00ff88" transparent opacity={0.35} sizeAttenuation />
    </points>
  )
}

/* ── Wireframe rotating molecule ───────────────────────────── */
function WireframeMolecule({ position = [0, 0, 0], scale = 1 }) {
  const groupRef = useRef()

  useFrame(({ clock }) => {
    if (!groupRef.current) return
    const t = clock.getElapsedTime()
    groupRef.current.rotation.x = t * 0.15
    groupRef.current.rotation.y = t * 0.2
    groupRef.current.rotation.z = t * 0.05
  })

  // Icosahedron as abstract molecule
  return (
    <group ref={groupRef} position={position} scale={scale}>
      <mesh>
        <icosahedronGeometry args={[2, 1]} />
        <meshBasicMaterial color="#00ff88" wireframe transparent opacity={0.15} />
      </mesh>
      <mesh>
        <icosahedronGeometry args={[2.5, 0]} />
        <meshBasicMaterial color="#4488ff" wireframe transparent opacity={0.08} />
      </mesh>
      <mesh>
        <dodecahedronGeometry args={[1.5, 0]} />
        <meshBasicMaterial color="#aa55ff" wireframe transparent opacity={0.1} />
      </mesh>
      {/* Glowing core */}
      <mesh>
        <sphereGeometry args={[0.4, 16, 16]} />
        <meshBasicMaterial color="#00ff88" transparent opacity={0.3} />
      </mesh>
      <pointLight color="#00ff88" intensity={2} distance={8} />
    </group>
  )
}

/* ── Orbital rings ─────────────────────────────────────────── */
function OrbitalRings({ position = [0, 0, 0] }) {
  const ref1 = useRef()
  const ref2 = useRef()
  const ref3 = useRef()

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime()
    if (ref1.current) ref1.current.rotation.z = t * 0.3
    if (ref2.current) ref2.current.rotation.x = t * 0.2
    if (ref3.current) {
      ref3.current.rotation.y = t * 0.25
      ref3.current.rotation.z = t * 0.1
    }
  })

  return (
    <group position={position}>
      <mesh ref={ref1} rotation={[Math.PI / 3, 0, 0]}>
        <torusGeometry args={[3.5, 0.015, 16, 100]} />
        <meshBasicMaterial color="#00ff88" transparent opacity={0.25} />
      </mesh>
      <mesh ref={ref2} rotation={[0, Math.PI / 4, Math.PI / 6]}>
        <torusGeometry args={[4, 0.015, 16, 100]} />
        <meshBasicMaterial color="#4488ff" transparent opacity={0.2} />
      </mesh>
      <mesh ref={ref3} rotation={[Math.PI / 5, Math.PI / 3, 0]}>
        <torusGeometry args={[4.5, 0.01, 16, 100]} />
        <meshBasicMaterial color="#aa55ff" transparent opacity={0.15} />
      </mesh>
    </group>
  )
}

/* ── Hexagonal grid floor ──────────────────────────────────── */
function HexGrid() {
  const ref = useRef()

  useFrame(({ clock }) => {
    if (!ref.current) return
    ref.current.material.opacity = 0.06 + Math.sin(clock.getElapsedTime() * 0.5) * 0.02
  })

  return (
    <mesh ref={ref} rotation={[-Math.PI / 2, 0, 0]} position={[0, -8, 0]}>
      <planeGeometry args={[60, 60, 30, 30]} />
      <meshBasicMaterial color="#00ff88" wireframe transparent opacity={0.06} />
    </mesh>
  )
}

export { DNAHelix, FloatingParticles, WireframeMolecule, OrbitalRings, HexGrid }
