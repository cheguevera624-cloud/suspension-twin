import React, { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { DAMPER_COLORS, sampleComfortColor } from "../../config/rideLabColors";
import type { DampingPreset } from "../../store/useRideLabStore";

interface XRayHypercarProps {
  speedKmh: number;
  selectedDamping: DampingPreset;
  xrayMode: boolean;
  playing: boolean;
  aw: number;
}

const WHEEL_RADIUS = 0.32;
const CORNERS: Array<{
  id: string;
  x: number;
  z: number;
  side: number;
}> = [
  { id: "FL", x: 1.32, z: 0.86, side: 1 },
  { id: "FR", x: 1.32, z: -0.86, side: -1 },
  { id: "RL", x: -1.32, z: 0.88, side: 1 },
  { id: "RR", x: -1.32, z: -0.88, side: -1 },
];

function buildBodyGeometry(): THREE.BufferGeometry {
  // Low, wide hypercar side profile extruded along Z and centered
  const s = new THREE.Shape();
  s.moveTo(-2.12, 0.24);
  s.lineTo(-2.05, 0.56);
  s.lineTo(-1.45, 0.66);
  s.quadraticCurveTo(-0.95, 0.72, -0.58, 0.96);
  s.quadraticCurveTo(-0.08, 1.08, 0.52, 0.95);
  s.quadraticCurveTo(1.15, 0.72, 1.85, 0.52);
  s.lineTo(2.14, 0.34);
  s.lineTo(2.08, 0.22);
  s.lineTo(-2.12, 0.24);

  const geo = new THREE.ExtrudeGeometry(s, {
    depth: 1.66,
    bevelEnabled: true,
    bevelSegments: 3,
    steps: 1,
    bevelSize: 0.08,
    bevelThickness: 0.1,
  });
  geo.translate(0, 0, -0.83);
  geo.computeVertexNormals();
  return geo;
}

function buildHelixGeometry(): THREE.TubeGeometry {
  const pts: THREE.Vector3[] = [];
  const turns = 6.5;
  const samples = 96;
  for (let i = 0; i <= samples; i += 1) {
    const t = i / samples;
    const ang = t * Math.PI * 2 * turns;
    pts.push(new THREE.Vector3(Math.cos(ang) * 0.052, t, Math.sin(ang) * 0.052));
  }
  const curve = new THREE.CatmullRomCurve3(pts);
  return new THREE.TubeGeometry(curve, 72, 0.011, 8, false);
}

export default function XRayHypercar({
  speedKmh,
  selectedDamping,
  xrayMode,
  playing,
  aw,
}: XRayHypercarProps) {
  useEffect(() => {
    console.info(
      "[Ride Lab] Using procedural X-ray hypercar fallback. Place a custom model at web/public/models/car.glb to override."
    );
  }, []);

  const bodyGeo = useMemo(() => buildBodyGeometry(), []);
  const bodyEdgesGeo = useMemo(() => new THREE.EdgesGeometry(bodyGeo, 18), [bodyGeo]);
  const helixGeo = useMemo(() => buildHelixGeometry(), []);

  useEffect(() => {
    return () => {
      bodyGeo.dispose();
      bodyEdgesGeo.dispose();
      helixGeo.dispose();
    };
  }, [bodyGeo, bodyEdgesGeo, helixGeo]);

  const bodyMat = useMemo(() => {
    const mat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color("#0f2438"),
      emissive: new THREE.Color("#38bdf8"),
      emissiveIntensity: 0.28,
      transmission: 0.6,
      thickness: 0.35,
      roughness: 0.15,
      metalness: 0.1,
      ior: 1.4,
      iridescence: 0.6,
      clearcoat: 1.0,
      clearcoatRoughness: 0.1,
      envMapIntensity: 1.2,
      transparent: true,
      opacity: 0.25,
      depthWrite: false,
    });

    mat.onBeforeCompile = (shader) => {
      shader.fragmentShader = shader.fragmentShader.replace(
        "#include <dithering_fragment>",
        `
        float fresnel = pow(1.0 - abs(dot(normalize(vNormal), normalize(vViewPosition))), 2.5);
        gl_FragColor.rgb += vec3(0.13, 0.83, 0.93) * fresnel * 0.55;
        #include <dithering_fragment>
        `
      );
    };
    return mat;
  }, []);

  useEffect(() => () => bodyMat.dispose(), [bodyMat]);

  const chassisRef = useRef<THREE.Group | null>(null);
  const wheelRefs = useRef<Array<THREE.Group | null>>([]);
  const spinRefs = useRef<Array<THREE.Group | null>>([]);
  const springRefs = useRef<Array<THREE.Mesh | null>>([]);
  const rodRefs = useRef<Array<THREE.Mesh | null>>([]);
  const brakeMatRefs = useRef<Array<THREE.MeshStandardMaterial | null>>([]);

  const smoothedAw = useRef<number>(aw);
  const targetColor = useMemo(() => new THREE.Color(), []);
  const phaseRef = useRef<number>(0);

  const damperColor = DAMPER_COLORS[selectedDamping];

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const speedMs = playing ? speedKmh / 3.6 : 0;
    if (playing) {
      phaseRef.current += dt * (1.8 + speedMs * 0.12);
    }

    // Smooth body emissive tint & X-ray opacity
    smoothedAw.current = THREE.MathUtils.damp(smoothedAw.current, aw, 4.5, dt);
    sampleComfortColor(smoothedAw.current, targetColor);
    bodyMat.emissive.lerp(targetColor, Math.min(1, dt * 6));
    bodyMat.opacity = THREE.MathUtils.damp(bodyMat.opacity, xrayMode ? 0.25 : 0.82, 7, dt);

    const heave = playing ? Math.sin(phaseRef.current * 2.1) * 0.018 : 0;
    const pitch = playing ? Math.sin(phaseRef.current * 1.4) * 0.012 : 0;
    if (chassisRef.current) {
      chassisRef.current.position.y = heave;
      chassisRef.current.rotation.z = pitch;
    }

    const spinStep = (speedMs / WHEEL_RADIUS) * dt;
    CORNERS.forEach((c, idx) => {
      const hop = playing
        ? Math.sin(phaseRef.current * 4.2 + (c.x > 0 ? 0 : 1.3) + c.side * 0.3) * 0.014
        : 0;
      const wheelGrp = wheelRefs.current[idx];
      if (wheelGrp) {
        wheelGrp.position.y = WHEEL_RADIUS + hop;
      }
      const spinGrp = spinRefs.current[idx];
      if (spinGrp) {
        spinGrp.rotation.z -= spinStep;
      }

      const cornerChassisY = 0.56 + heave + c.x * pitch;
      const wheelTopY = WHEEL_RADIUS + hop + 0.02;
      const springLen = Math.max(0.14, cornerChassisY - wheelTopY);

      const springMesh = springRefs.current[idx];
      if (springMesh) {
        springMesh.position.y = wheelTopY;
        springMesh.scale.y = springLen;
      }
      const rodMesh = rodRefs.current[idx];
      if (rodMesh) {
        rodMesh.position.y = wheelTopY + springLen * 0.5;
      }
      const brakeMat = brakeMatRefs.current[idx];
      if (brakeMat) {
        brakeMat.emissiveIntensity = 1.6 + Math.abs(hop) * 45.0;
      }
    });
  });

  const spokes = useMemo(() => Array.from({ length: 10 }, (_, i) => (i / 10) * Math.PI * 2), []);

  return (
    <group>
      {/* Sprung Hypercar Body */}
      <group ref={chassisRef}>
        <mesh geometry={bodyGeo} material={bodyMat} castShadow receiveShadow />
        <lineSegments geometry={bodyEdgesGeo}>
          <lineBasicMaterial color="#22d3ee" transparent opacity={0.35} />
        </lineSegments>

        {/* Canopy Tint */}
        <mesh position={[-0.06, 0.88, 0]} castShadow>
          <boxGeometry args={[1.15, 0.2, 1.18]} />
          <meshPhysicalMaterial
            color="#020617"
            transmission={0.45}
            roughness={0.08}
            ior={1.5}
            transparent
            opacity={xrayMode ? 0.25 : 0.72}
          />
        </mesh>

        {/* Front Splitter */}
        <mesh position={[1.98, 0.2, 0]} castShadow>
          <boxGeometry args={[0.42, 0.04, 1.88]} />
          <meshStandardMaterial color="#0f172a" roughness={0.35} metalness={0.6} />
        </mesh>

        {/* Rear Diffuser */}
        <mesh position={[-2.02, 0.24, 0]} castShadow>
          <boxGeometry args={[0.35, 0.12, 1.8]} />
          <meshStandardMaterial color="#0f172a" roughness={0.4} metalness={0.7} />
        </mesh>

        {/* Rear Wing */}
        <group position={[-1.92, 0.94, 0]}>
          <mesh castShadow>
            <boxGeometry args={[0.34, 0.04, 1.92]} />
            <meshStandardMaterial color="#0f172a" roughness={0.25} metalness={0.7} />
          </mesh>
          <mesh position={[0.04, -0.18, 0.42]}>
            <boxGeometry args={[0.08, 0.34, 0.04]} />
            <meshStandardMaterial color="#1e293b" metalness={0.8} roughness={0.3} />
          </mesh>
          <mesh position={[0.04, -0.18, -0.42]}>
            <boxGeometry args={[0.08, 0.34, 0.04]} />
            <meshStandardMaterial color="#1e293b" metalness={0.8} roughness={0.3} />
          </mesh>
        </group>

        {/* Headlight & Taillight Emissive Strips */}
        <mesh position={[2.06, 0.43, 0.58]}>
          <boxGeometry args={[0.08, 0.04, 0.36]} />
          <meshStandardMaterial color="#e0f2fe" emissive="#38bdf8" emissiveIntensity={2.2} />
        </mesh>
        <mesh position={[2.06, 0.43, -0.58]}>
          <boxGeometry args={[0.08, 0.04, 0.36]} />
          <meshStandardMaterial color="#e0f2fe" emissive="#38bdf8" emissiveIntensity={2.2} />
        </mesh>
        <mesh position={[-2.08, 0.48, 0]}>
          <boxGeometry args={[0.05, 0.04, 1.5]} />
          <meshStandardMaterial color="#ff3b30" emissive="#ff3b30" emissiveIntensity={2.0} />
        </mesh>
      </group>

      {/* 4 Suspension Corners + Wheels + Internals */}
      {CORNERS.map((c, idx) => (
        <group key={c.id}>
          {/* Coil Spring */}
          <mesh
            ref={(el) => {
              springRefs.current[idx] = el;
            }}
            position={[c.x, 0.34, c.z * 0.72]}
            geometry={helixGeo}
          >
            <meshStandardMaterial color="#e2e8f0" metalness={0.85} roughness={0.2} />
          </mesh>

          {/* Damper Outer Tube (colored by damping preset) */}
          <mesh position={[c.x - 0.08, 0.5, c.z * 0.72]}>
            <cylinderGeometry args={[0.028, 0.028, 0.22, 12]} />
            <meshStandardMaterial
              color={damperColor}
              emissive={damperColor}
              emissiveIntensity={0.45}
              metalness={0.6}
              roughness={0.25}
            />
          </mesh>

          {/* Damper Sliding Rod */}
          <mesh
            ref={(el) => {
              rodRefs.current[idx] = el;
            }}
            position={[c.x - 0.08, 0.38, c.z * 0.72]}
          >
            <cylinderGeometry args={[0.013, 0.013, 0.24, 10]} />
            <meshStandardMaterial color="#cbd5e1" metalness={0.9} roughness={0.15} />
          </mesh>

          {/* Upper & Lower Control Arms */}
          <mesh position={[c.x, 0.41, c.z * 0.56]} rotation={[c.side * 0.08, 0, 0]}>
            <boxGeometry args={[0.09, 0.022, 0.44]} />
            <meshStandardMaterial color="#475569" metalness={0.7} roughness={0.35} />
          </mesh>
          <mesh position={[c.x, 0.29, c.z * 0.56]} rotation={[-c.side * 0.05, 0, 0]}>
            <boxGeometry args={[0.11, 0.026, 0.48]} />
            <meshStandardMaterial color="#334155" metalness={0.7} roughness={0.35} />
          </mesh>

          {/* Wheel & Glowing Brake Disc */}
          <group
            ref={(el) => {
              wheelRefs.current[idx] = el;
            }}
            position={[c.x, WHEEL_RADIUS, c.z]}
          >
            {/* Brake Caliper */}
            <mesh position={[-0.14, 0.05, -c.side * 0.03]}>
              <boxGeometry args={[0.09, 0.13, 0.08]} />
              <meshStandardMaterial color="#ff3b30" metalness={0.5} roughness={0.3} />
            </mesh>

            {/* Spinning Assembly */}
            <group
              ref={(el) => {
                spinRefs.current[idx] = el;
              }}
            >
              {/* Tyre */}
              <mesh rotation={[Math.PI / 2, 0, 0]} castShadow>
                <cylinderGeometry args={[WHEEL_RADIUS, WHEEL_RADIUS, 0.24, 28]} />
                <meshStandardMaterial color="#0f172a" roughness={0.85} metalness={0.05} />
              </mesh>
              {/* Alloy Rim Barrel */}
              <mesh rotation={[Math.PI / 2, 0, 0]}>
                <cylinderGeometry args={[0.21, 0.21, 0.246, 24]} />
                <meshStandardMaterial color="#94a3b8" metalness={0.88} roughness={0.2} />
              </mesh>
              {/* 10 Spokes */}
              {spokes.map((ang, sIdx) => (
                <mesh
                  key={sIdx}
                  position={[Math.cos(ang) * 0.1, Math.sin(ang) * 0.1, c.side * 0.11]}
                  rotation={[0, 0, ang]}
                >
                  <boxGeometry args={[0.19, 0.02, 0.02]} />
                  <meshStandardMaterial color="#e2e8f0" metalness={0.9} roughness={0.18} />
                </mesh>
              ))}
              {/* Glowing Red Brake Disc */}
              <mesh rotation={[Math.PI / 2, 0, 0]} position={[0, 0, -c.side * 0.03]}>
                <cylinderGeometry args={[0.165, 0.165, 0.024, 24]} />
                <meshStandardMaterial
                  ref={(el) => {
                    brakeMatRefs.current[idx] = el;
                  }}
                  color="#7f1d1d"
                  emissive="#ff3b30"
                  emissiveIntensity={2.0}
                  metalness={0.6}
                  roughness={0.3}
                />
              </mesh>
            </group>
          </group>
        </group>
      ))}
    </group>
  );
}
