import React, { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { OrbitControls, Grid } from "@react-three/drei";
import * as THREE from "three";

export interface PlaybackSeries {
  time_s: number[];
  fused_body_disp?: (number | null)[];
  fused_wheel_disp?: (number | null)[];
  fused_road_elevation?: (number | null)[];
  fused_body_acc?: (number | null)[];
  fused_suspension_travel?: (number | null)[];
  raw_body_acc?: (number | null)[];
  raw_suspension_travel?: (number | null)[];
  twin_body_acc?: (number | null)[];
}

interface QuarterCarSceneProps {
  playback: PlaybackSeries | null;
  timeIndexRef: React.MutableRefObject<number>;
  isPlaying: boolean;
  playbackSpeed: number;
  exaggeration: number;
  speedKmh: number;
  onTimeTick: (idx: number) => void;
}

function createSpringGeometry(turns = 7, radius = 0.09, tubeRadius = 0.016): THREE.TubeGeometry {
  const points: THREE.Vector3[] = [];
  const totalPoints = turns * 20;
  for (let i = 0; i <= totalPoints; i++) {
    const u = i / totalPoints;
    const angle = u * turns * Math.PI * 2;
    points.push(new THREE.Vector3(Math.cos(angle) * radius, u, Math.sin(angle) * radius));
  }
  const curve = new THREE.CatmullRomCurve3(points);
  return new THREE.TubeGeometry(curve, totalPoints, tubeRadius, 8, false);
}

export default function QuarterCarScene({
  playback,
  timeIndexRef,
  isPlaying,
  playbackSpeed,
  exaggeration,
  speedKmh,
  onTimeTick,
}: QuarterCarSceneProps) {
  const bodyRef = useRef<THREE.Group>(null);
  const wheelGroupRef = useRef<THREE.Group>(null);
  const wheelSpinRef = useRef<THREE.Group>(null);
  const springRef = useRef<THREE.Mesh>(null);
  const damperRodRef = useRef<THREE.Mesh>(null);
  const damperCylRef = useRef<THREE.Mesh>(null);
  const roadGeoRef = useRef<THREE.PlaneGeometry>(null);

  const springGeo = useMemo(() => createSpringGeometry(7, 0.09, 0.016), []);
  const roadSegments = 120;
  const yWheel0 = 0.35;
  const yBody0 = 1.45;

  useFrame((_, delta) => {
    if (!playback || !playback.time_s?.length) return;
    const n = playback.time_s.length;
    const dt = 0.01; // 100 Hz playback
    const effDelta = delta * playbackSpeed;

    if (isPlaying) {
      timeIndexRef.current = (timeIndexRef.current + effDelta / dt) % n;
      onTimeTick(timeIndexRef.current);
    }

    const idxFloat = timeIndexRef.current;
    const i0 = Math.floor(idxFloat) % n;
    const i1 = (i0 + 1) % n;
    const frac = idxFloat - Math.floor(idxFloat);

    const interp = (arr?: (number | null)[]) => {
      if (!arr) return 0;
      const a = arr[i0] ?? 0;
      const b = arr[i1] ?? a;
      return a + frac * (b - a);
    };

    const zs = interp(playback.fused_body_disp) * exaggeration;
    const zu = interp(playback.fused_wheel_disp) * exaggeration;
    const wheelY = yWheel0 + zu;
    const bodyY = yBody0 + zs;

    if (wheelGroupRef.current) {
      wheelGroupRef.current.position.y = wheelY;
    }
    if (wheelSpinRef.current && isPlaying) {
      const speedMs = (speedKmh || 50) / 3.6;
      wheelSpinRef.current.rotation.z -= (speedMs / yWheel0) * effDelta;
    }
    if (bodyRef.current) {
      bodyRef.current.position.y = bodyY;
    }

    const mountBottom = wheelY + 0.18;
    const mountTop = bodyY - 0.18;
    const span = Math.max(0.15, mountTop - mountBottom);

    if (springRef.current) {
      springRef.current.position.y = mountBottom;
      springRef.current.scale.y = span;
    }
    if (damperCylRef.current) {
      damperCylRef.current.position.y = mountBottom + 0.22;
    }
    if (damperRodRef.current) {
      damperRodRef.current.position.y = mountTop - 0.22;
    }

    if (roadGeoRef.current && playback.fused_road_elevation) {
      const posAttr = roadGeoRef.current.attributes.position;
      const roadArr = playback.fused_road_elevation;
      const speedMs = (speedKmh || 50) / 3.6;
      for (let v = 0; v < posAttr.count; v++) {
        const x = posAttr.getX(v);
        const sampleOffset = x / Math.max(speedMs, 1.0) / dt;
        const rIdx = Math.max(0, Math.min(n - 1, Math.round(idxFloat + sampleOffset)));
        const zr = (roadArr[rIdx] ?? 0) * exaggeration;
        posAttr.setZ(v, zr);
      }
      posAttr.needsUpdate = true;
      roadGeoRef.current.computeVertexNormals();
    }
  });

  return (
    <>
      <color attach="background" args={["#0b0f17"]} />
      <ambientLight intensity={0.55} />
      <directionalLight position={[5, 8, 5]} intensity={1.2} castShadow />
      <pointLight position={[-4, 3, -3]} intensity={0.5} color="#60a5fa" />

      {/* Sprung Mass (Vehicle Body) */}
      <group ref={bodyRef} position={[0, yBody0, 0]}>
        <mesh castShadow>
          <boxGeometry args={[1.5, 0.36, 0.9]} />
          <meshStandardMaterial color="#3b82f6" metalness={0.45} roughness={0.35} />
        </mesh>
        <mesh position={[0, 0.22, 0]}>
          <boxGeometry args={[1.05, 0.14, 0.78]} />
          <meshStandardMaterial color="#1e293b" metalness={0.6} roughness={0.3} />
        </mesh>
      </group>

      {/* Helical Coil Spring */}
      <mesh ref={springRef} geometry={springGeo} position={[-0.22, yWheel0 + 0.18, 0]}>
        <meshStandardMaterial color="#f59e0b" metalness={0.7} roughness={0.25} />
      </mesh>

      {/* Hydraulic Damper */}
      <mesh ref={damperCylRef} position={[0.22, yWheel0 + 0.4, 0]}>
        <cylinderGeometry args={[0.048, 0.048, 0.45, 20]} />
        <meshStandardMaterial color="#475569" metalness={0.75} roughness={0.25} />
      </mesh>
      <mesh ref={damperRodRef} position={[0.22, yBody0 - 0.4, 0]}>
        <cylinderGeometry args={[0.022, 0.022, 0.45, 16]} />
        <meshStandardMaterial color="#e2e8f0" metalness={0.9} roughness={0.15} />
      </mesh>

      {/* Unsprung Mass (Wheel + Hub) */}
      <group ref={wheelGroupRef} position={[0, yWheel0, 0]}>
        <group ref={wheelSpinRef}>
          <mesh rotation={[Math.PI / 2, 0, 0]} castShadow>
            <cylinderGeometry args={[yWheel0, yWheel0, 0.28, 36]} />
            <meshStandardMaterial color="#1e293b" roughness={0.85} metalness={0.1} />
          </mesh>
          <mesh rotation={[Math.PI / 2, 0, 0]}>
            <cylinderGeometry args={[0.2, 0.2, 0.29, 20]} />
            <meshStandardMaterial color="#94a3b8" metalness={0.85} roughness={0.2} />
          </mesh>
          <mesh position={[0, 0.12, 0.15]}>
            <boxGeometry args={[0.04, 0.16, 0.02]} />
            <meshStandardMaterial color="#38bdf8" />
          </mesh>
        </group>
        <mesh position={[0, 0.16, 0]}>
          <boxGeometry args={[0.56, 0.06, 0.16]} />
          <meshStandardMaterial color="#64748b" metalness={0.6} roughness={0.35} />
        </mesh>
      </group>

      {/* Scrolling 3D Road Ribbon */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0, 0]} receiveShadow>
        <planeGeometry ref={roadGeoRef} args={[12, 1.4, roadSegments, 1]} />
        <meshStandardMaterial color="#334155" roughness={0.9} metalness={0.05} side={THREE.DoubleSide} />
      </mesh>

      <Grid
        position={[0, -0.02, 0]}
        args={[16, 16]}
        cellColor="#1e293b"
        sectionColor="#334155"
        fadeDistance={16}
      />

      <OrbitControls makeDefault target={[0, 0.85, 0]} minDistance={2.2} maxDistance={8} />
    </>
  );
}
