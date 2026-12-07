import React, { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import type { QualityLevel } from "../../store/useRideLabStore";
import type { VehicleState } from "../../types/vehicleState";

interface MotionEffectsProps {
  vehicleStateRef: React.MutableRefObject<VehicleState>;
  quality: QualityLevel;
  playing: boolean;
  eventNonce: number;
  reducedMotion: boolean;
}

const MAX_STREAKS = 36;
const MAX_PARTICLES = 48;
const WHEEL_POSITIONS: Array<[number, number]> = [
  [1.32, 0.86],
  [1.32, -0.86],
  [-1.32, 0.88],
  [-1.32, -0.88],
];

interface Particle {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  life: number;
  maxLife: number;
}

export default function MotionEffects({
  vehicleStateRef,
  quality,
  playing,
  eventNonce,
  reducedMotion,
}: MotionEffectsProps) {
  const streaksRef = useRef<THREE.InstancedMesh | null>(null);
  const streaksMatRef = useRef<THREE.MeshBasicMaterial | null>(null);
  const particlesRef = useRef<THREE.InstancedMesh | null>(null);
  const flashRefs = useRef<Array<THREE.Mesh | null>>([]);
  const flashMatsRef = useRef<Array<THREE.MeshBasicMaterial | null>>([]);
  const flashLifeRef = useRef<number[]>([0, 0, 0, 0]);

  const dummy = useMemo(() => new THREE.Object3D(), []);
  const activeStreaks = quality === "high" ? MAX_STREAKS : MAX_STREAKS / 2;

  const streakSeeds = useMemo(
    () =>
      Array.from({ length: MAX_STREAKS }, (_, i) => {
        const isWheel = i < 20;
        const w = WHEEL_POSITIONS[i % 4];
        return {
          baseX: isWheel ? w[0] - 0.5 : -2.1 - (i % 4) * 0.35,
          y: isWheel ? 0.14 + (i % 3) * 0.11 : 0.35 + ((i * 17) % 5) * 0.12,
          z: isWheel ? w[1] + ((i % 3) - 1) * 0.06 : (((i * 23) % 10) / 10 - 0.5) * 1.7,
          phase: (i * 0.37) % 1,
          isRed: i % 2 === 0,
        };
      }),
    []
  );

  useEffect(() => {
    if (!streaksRef.current) return;
    const blue = new THREE.Color("#38bdf8");
    const red = new THREE.Color("#ef4444");
    for (let i = 0; i < MAX_STREAKS; i += 1) {
      streaksRef.current.setColorAt(i, streakSeeds[i].isRed ? red : blue);
    }
    if (streaksRef.current.instanceColor) {
      streaksRef.current.instanceColor.needsUpdate = true;
    }
  }, [streakSeeds]);

  const particles = useRef<Particle[]>(
    Array.from({ length: MAX_PARTICLES }, () => ({
      x: 0,
      y: -10,
      z: 0,
      vx: 0,
      vy: 0,
      vz: 0,
      life: 0,
      maxLife: 0.5,
    }))
  );

  const spawnImpactBurst = (wheelIdx: number) => {
    if (quality === "low") return;
    const w = WHEEL_POSITIONS[wheelIdx % 4];
    let spawned = 0;
    for (let i = 0; i < MAX_PARTICLES && spawned < 14; i += 1) {
      const p = particles.current[i];
      if (p.life <= 0) {
        p.x = w[0] + (Math.random() - 0.5) * 0.18;
        p.y = 0.04;
        p.z = w[1] + (Math.random() - 0.5) * 0.18;
        p.vx = -2.5 - Math.random() * 4.0;
        p.vy = 1.2 + Math.random() * 2.4;
        p.vz = (Math.random() - 0.5) * 1.4;
        p.maxLife = 0.35 + Math.random() * 0.25;
        p.life = p.maxLife;
        spawned += 1;
      }
    }
    flashLifeRef.current[wheelIdx] = 0.24;
  };

  useEffect(() => {
    if (eventNonce > 0) {
      spawnImpactBurst(0);
      spawnImpactBurst(1);
    }
  }, [eventNonce, quality]);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const st = vehicleStateRef.current;
    const speedNorm = THREE.MathUtils.clamp((st.vehicleSpeed - 15) / 105, 0, 1);

    // 1. Instanced Speed Streaks
    if (streaksRef.current && streaksMatRef.current) {
      const showStreaks = !reducedMotion && playing && st.vehicleSpeed > 25;
      streaksRef.current.visible = showStreaks;
      if (showStreaks) {
        streaksMatRef.current.opacity = 0.15 + speedNorm * 0.55;
        const streakLen = 0.4 + speedNorm * 1.8;
        const speedStep = (st.vehicleSpeed / 3.6) * dt * 0.45;
        for (let i = 0; i < MAX_STREAKS; i += 1) {
          if (i >= activeStreaks) {
            dummy.position.set(0, -100, 0);
            dummy.scale.set(0, 0, 0);
          } else {
            const s = streakSeeds[i];
            s.phase = (s.phase + speedStep) % 1;
            const x = s.baseX - s.phase * (1.8 + speedNorm * 2.5);
            dummy.position.set(x, s.y, s.z);
            dummy.scale.set(streakLen, 1, 1);
          }
          dummy.updateMatrix();
          streaksRef.current.setMatrixAt(i, dummy.matrix);
        }
        streaksRef.current.instanceMatrix.needsUpdate = true;
      }
    }

    // 2. Wheel unload detection -> tyre contact flash + sparks (High quality)
    for (let w = 0; w < 4; w += 1) {
      if (Math.abs(st.wheelHop[w]) > 0.018 && flashLifeRef.current[w] <= 0) {
        flashLifeRef.current[w] = 0.22;
        if (quality === "high" && Math.abs(st.wheelHop[w]) > 0.024) {
          spawnImpactBurst(w);
        }
      }
      if (flashLifeRef.current[w] > 0) {
        flashLifeRef.current[w] = Math.max(0, flashLifeRef.current[w] - dt);
      }
      const fm = flashMatsRef.current[w];
      const fMesh = flashRefs.current[w];
      if (fm && fMesh) {
        const a = flashLifeRef.current[w] / 0.22;
        fMesh.visible = a > 0.01;
        fm.opacity = a * 0.75;
        const s = 1.0 + (1.0 - a) * 0.6;
        fMesh.scale.set(s, s, 1);
      }
    }

    // 3. Dust & Spark Particles (High quality only)
    if (particlesRef.current) {
      particlesRef.current.visible = quality === "high";
      if (quality === "high") {
        for (let i = 0; i < MAX_PARTICLES; i += 1) {
          const p = particles.current[i];
          if (p.life > 0) {
            p.life = Math.max(0, p.life - dt);
            p.vy -= 9.81 * dt;
            p.x += p.vx * dt;
            p.y = Math.max(0.02, p.y + p.vy * dt);
            p.z += p.vz * dt;
            const sc = (p.life / p.maxLife) * 0.045;
            dummy.position.set(p.x, p.y, p.z);
            dummy.scale.setScalar(sc);
          } else {
            dummy.position.set(0, -100, 0);
            dummy.scale.setScalar(0);
          }
          dummy.updateMatrix();
          particlesRef.current.setMatrixAt(i, dummy.matrix);
        }
        particlesRef.current.instanceMatrix.needsUpdate = true;
      }
    }
  });

  return (
    <group>
      {/* Instanced Blue & Red Speed Streaks */}
      <instancedMesh ref={streaksRef} args={[undefined, undefined, MAX_STREAKS]}>
        <boxGeometry args={[1.0, 0.012, 0.022]} />
        <meshBasicMaterial
          ref={streaksMatRef}
          transparent
          opacity={0.45}
          toneMapped={false}
        />
      </instancedMesh>

      {/* Instanced Dust & Spark Particles */}
      <instancedMesh ref={particlesRef} args={[undefined, undefined, MAX_PARTICLES]}>
        <dodecahedronGeometry args={[1, 0]} />
        <meshStandardMaterial
          color="#fbbf24"
          emissive="#f59e0b"
          emissiveIntensity={2.0}
          roughness={0.4}
        />
      </instancedMesh>

      {/* Tyre Contact Flash Rings on Floor */}
      {WHEEL_POSITIONS.map(([wx, wz], idx) => (
        <mesh
          key={idx}
          ref={(el) => {
            flashRefs.current[idx] = el;
          }}
          visible={false}
          rotation={[-Math.PI / 2, 0, 0]}
          position={[wx, 0.008, wz]}
        >
          <ringGeometry args={[0.14, 0.28, 24]} />
          <meshBasicMaterial
            ref={(el) => {
              flashMatsRef.current[idx] = el;
            }}
            color="#38bdf8"
            transparent
            opacity={0}
            side={THREE.DoubleSide}
          />
        </mesh>
      ))}
    </group>
  );
}
