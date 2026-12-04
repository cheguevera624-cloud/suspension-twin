import React, { useEffect, useMemo, useRef } from "react";
import { Environment, Grid, Lightformer, MeshReflectorMaterial } from "@react-three/drei";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import type { QualityLevel, ThemeMode } from "../../store/useRideLabStore";

interface RoadEnvironmentProps {
  theme: ThemeMode;
  quality: QualityLevel;
  speedKmh: number;
  playing: boolean;
}

function createRoadTexture(isDark: boolean): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext("2d")!;

  ctx.fillStyle = isDark ? "#131b2b" : "#cbd5e1";
  ctx.fillRect(0, 0, 512, 512);

  // Subtle asphalt grain
  for (let i = 0; i < 3500; i += 1) {
    const x = Math.random() * 512;
    const y = Math.random() * 512;
    ctx.fillStyle = isDark ? "rgba(255,255,255,0.03)" : "rgba(15,23,42,0.04)";
    ctx.fillRect(x, y, 2, 2);
  }

  // Edge lines
  ctx.fillStyle = isDark ? "#22d3ee" : "#0284c7";
  ctx.fillRect(0, 18, 512, 8);
  ctx.fillRect(0, 486, 512, 8);

  // Dashed center line
  ctx.fillStyle = isDark ? "#e2e8f0" : "#ffffff";
  for (let x = 24; x < 512; x += 128) {
    ctx.fillRect(x, 250, 72, 12);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(16, 1);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

const POLE_COUNT = 18;
const POLE_SPAN = 72;

export default function RoadEnvironment({
  theme,
  quality,
  speedKmh,
  playing,
}: RoadEnvironmentProps) {
  const isDark = theme === "dark";
  const bgColor = isDark ? "#0b1220" : "#eef2f7";

  const roadTex = useMemo(() => createRoadTexture(isDark), [isDark]);
  useEffect(() => () => roadTex.dispose(), [roadTex]);

  const polesRef = useRef<THREE.InstancedMesh | null>(null);
  const offsetRef = useRef<number>(0);
  const dummy = useMemo(() => new THREE.Object3D(), []);

  useFrame((_, delta) => {
    const speedMs = playing ? speedKmh / 3.6 : 0;
    const dt = Math.min(delta, 0.05);
    offsetRef.current += speedMs * dt;
    roadTex.offset.x = (offsetRef.current / 3.2) % 1;

    if (polesRef.current) {
      for (let i = 0; i < POLE_COUNT; i += 1) {
        const side = i % 2 === 0 ? -3.1 : 3.1;
        const base = ((Math.floor(i / 2) / (POLE_COUNT / 2)) * POLE_SPAN - offsetRef.current) % POLE_SPAN;
        const x = ((base + POLE_SPAN) % POLE_SPAN) - POLE_SPAN * 0.5;
        dummy.position.set(x, 1.4, side);
        dummy.updateMatrix();
        polesRef.current.setMatrixAt(i, dummy.matrix);
      }
      polesRef.current.instanceMatrix.needsUpdate = true;
    }
  });

  return (
    <>
      <color attach="background" args={[bgColor]} />
      <fog attach="fog" args={[bgColor, 14, 46]} />

      {/* Procedural HDRI Environment (zero external network fetches) */}
      <Environment resolution={256} frames={1}>
        <group rotation={[-Math.PI / 3, 0, 0]}>
          <Lightformer
            form="rect"
            intensity={isDark ? 2.2 : 3.2}
            color={isDark ? "#e0f2fe" : "#ffffff"}
            scale={[14, 4, 1]}
            position={[0, 6, -4]}
          />
          <Lightformer
            form="rect"
            intensity={isDark ? 1.8 : 1.4}
            color="#22d3ee"
            scale={[10, 2, 1]}
            position={[-6, 3, 4]}
            target={[0, 0, 0]}
          />
          <Lightformer
            form="rect"
            intensity={isDark ? 1.3 : 1.8}
            color="#f59e0b"
            scale={[8, 2, 1]}
            position={[6, 2, 4]}
            target={[0, 0, 0]}
          />
        </group>
      </Environment>

      <ambientLight intensity={isDark ? 0.35 : 0.75} />
      <directionalLight
        position={[7, 11, 6]}
        intensity={isDark ? 1.8 : 2.1}
        castShadow={quality === "high"}
        shadow-mapSize={quality === "high" ? [1024, 1024] : [512, 512]}
        shadow-camera-near={1}
        shadow-camera-far={30}
        shadow-camera-left={-6}
        shadow-camera-right={6}
        shadow-camera-top={6}
        shadow-camera-bottom={-6}
      />
      <directionalLight position={[-6, 3, -5]} intensity={0.9} color="#22d3ee" />

      {/* Reflective Studio / Night Floor */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.004, 0]} receiveShadow>
        <planeGeometry args={[90, 90]} />
        <MeshReflectorMaterial
          blur={[240, 80]}
          resolution={quality === "high" ? 512 : 256}
          mixBlur={1}
          mixStrength={quality === "high" ? 1.15 : 0.35}
          roughness={isDark ? 0.45 : 0.35}
          depthScale={0.4}
          minDepthThreshold={0.4}
          maxDepthThreshold={1.4}
          color={isDark ? "#0d1628" : "#dce3ed"}
          metalness={0.35}
          mirror={quality === "high" ? 0.45 : 0.12}
        />
      </mesh>

      <Grid
        position={[0, 0.001, 0]}
        args={[60, 60]}
        cellSize={1}
        cellThickness={0.5}
        cellColor={isDark ? "#1e293b" : "#cbd5e1"}
        sectionSize={5}
        sectionThickness={1}
        sectionColor={isDark ? "#334155" : "#94a3b8"}
        fadeDistance={32}
        fadeStrength={1.2}
      />

      {/* Scrolling Road Strip */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.003, 0]} receiveShadow>
        <planeGeometry args={[72, 4.4]} />
        <meshStandardMaterial map={roadTex} roughness={0.65} metalness={0.1} />
      </mesh>

      {/* Instanced Roadside Light Poles */}
      <instancedMesh ref={polesRef} args={[undefined, undefined, POLE_COUNT]}>
        <cylinderGeometry args={[0.035, 0.045, 2.8, 8]} />
        <meshStandardMaterial
          color={isDark ? "#334155" : "#64748b"}
          emissive={isDark ? "#22d3ee" : "#000000"}
          emissiveIntensity={isDark ? 0.25 : 0}
          metalness={0.6}
          roughness={0.35}
        />
      </instancedMesh>
    </>
  );
}
