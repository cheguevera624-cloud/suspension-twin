import React, { useEffect, useMemo, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { ContactShadows, Environment, Lightformer, OrbitControls } from "@react-three/drei";
import { Bloom, EffectComposer, SSAO, Vignette } from "@react-three/postprocessing";
import * as THREE from "three";

export type CameraPreset = "orbit" | "chase" | "side";

export interface PlaybackSeries {
  time_s: number[];
  fused_body_disp?: (number | null)[];
  fused_wheel_disp?: (number | null)[];
  fused_rear_wheel_disp?: (number | null)[];
  fused_pitch_rad?: (number | null)[];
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
  showGhost: boolean;
  cameraPreset: CameraPreset;
  onTimeTick: (idx: number) => void;
  onFpsUpdate: (fps: number) => void;
}

const WHEEL_POSITIONS: [number, number][] = [
  [1.15, 0.78],   // Front Left
  [1.15, -0.78],  // Front Right
  [-1.15, 0.78],  // Rear Left
  [-1.15, -0.78], // Rear Right
];

const ROADSIDE_COUNT = 10;
const ROADSIDE_SPACING = 3.2;

function createSpringGeometry(turns = 7, radius = 0.068, tubeRadius = 0.013): THREE.TubeGeometry {
  const points: THREE.Vector3[] = [];
  const totalPoints = turns * 18;
  for (let i = 0; i <= totalPoints; i++) {
    const u = i / totalPoints;
    const angle = u * turns * Math.PI * 2;
    points.push(new THREE.Vector3(Math.cos(angle) * radius, u, Math.sin(angle) * radius));
  }
  return new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points), totalPoints, tubeRadius, 8, false);
}

function createSedanBodyGeometry(): THREE.ExtrudeGeometry {
  const shape = new THREE.Shape();
  shape.moveTo(-1.85, -0.14);
  shape.lineTo(-1.55, -0.14);
  shape.absarc(-1.15, -0.14, 0.4, Math.PI, 0, true);
  shape.lineTo(0.75, -0.14);
  shape.absarc(1.15, -0.14, 0.4, Math.PI, 0, true);
  shape.lineTo(1.88, -0.14);
  shape.lineTo(1.94, 0.08);
  shape.lineTo(1.42, 0.24);
  shape.lineTo(0.72, 0.62);
  shape.lineTo(-0.78, 0.62);
  shape.lineTo(-1.52, 0.28);
  shape.lineTo(-1.88, 0.14);
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 1.48,
    bevelEnabled: true,
    bevelSegments: 2,
    steps: 1,
    bevelSize: 0.04,
    bevelThickness: 0.04,
  });
  geo.center();
  return geo;
}

function createAsphaltTextures(): { map: THREE.CanvasTexture; roughnessMap: THREE.CanvasTexture } {
  const cMap = document.createElement("canvas");
  cMap.width = 512;
  cMap.height = 256;
  const ctx = cMap.getContext("2d")!;
  ctx.fillStyle = "#161c26";
  ctx.fillRect(0, 0, 512, 256);

  const cRough = document.createElement("canvas");
  cRough.width = 512;
  cRough.height = 256;
  const rCtx = cRough.getContext("2d")!;
  rCtx.fillStyle = "#d4d4d4";
  rCtx.fillRect(0, 0, 512, 256);

  for (let i = 0; i < 7000; i++) {
    const x = (i * 73) % 512;
    const y = (i * 137) % 256;
    const shade = 20 + ((i * 19) % 24);
    ctx.fillStyle = `rgb(${shade}, ${shade + 4}, ${shade + 10})`;
    ctx.fillRect(x, y, 2, 2);

    const rShade = 180 + ((i * 29) % 70);
    rCtx.fillStyle = `rgb(${rShade}, ${rShade}, ${rShade})`;
    rCtx.fillRect(x, y, 2, 2);
  }

  ctx.fillStyle = "#cbd5e1";
  ctx.fillRect(0, 12, 512, 6);
  ctx.fillRect(0, 238, 512, 6);

  ctx.fillStyle = "#facc15";
  for (let x = 20; x < 512; x += 128) {
    ctx.fillRect(x, 124, 68, 8);
  }

  const map = new THREE.CanvasTexture(cMap);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.ClampToEdgeWrapping;
  map.repeat.set(8, 1);
  map.anisotropy = 8;

  const roughnessMap = new THREE.CanvasTexture(cRough);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.ClampToEdgeWrapping;
  roughnessMap.repeat.set(8, 1);

  return { map, roughnessMap };
}

export default function QuarterCarScene({
  playback,
  timeIndexRef,
  isPlaying,
  playbackSpeed,
  exaggeration,
  speedKmh,
  showGhost,
  cameraPreset,
  onTimeTick,
  onFpsUpdate,
}: QuarterCarSceneProps) {
  const { camera } = useThree();
  const controlsRef = useRef<any>(null);

  const bodyRef = useRef<THREE.Group>(null);
  const ghostBodyRef = useRef<THREE.Group>(null);
  const wheelGroupRefs = useRef<(THREE.Group | null)[]>([null, null, null, null]);
  const wheelSpinRefs = useRef<(THREE.Group | null)[]>([null, null, null, null]);
  const springRefs = useRef<(THREE.Mesh | null)[]>([null, null, null, null]);
  const damperCylRefs = useRef<(THREE.Mesh | null)[]>([null, null, null, null]);
  const damperRodRefs = useRef<(THREE.Mesh | null)[]>([null, null, null, null]);
  const roadsideRefs = useRef<(THREE.Group | null)[]>([]);
  const roadGeoRef = useRef<THREE.PlaneGeometry>(null);

  const scrollOffsetRef = useRef(0);
  const fpsFramesRef = useRef(0);
  const fpsClockRef = useRef(0);

  const springGeo = useMemo(() => createSpringGeometry(7, 0.068, 0.013), []);
  const carBodyGeo = useMemo(() => createSedanBodyGeometry(), []);
  const { map: roadMap, roughnessMap: roadRough } = useMemo(() => createAsphaltTextures(), []);

  const roadSegments = 140;
  const yWheel0 = 0.34;
  const yBody0 = 0.92;

  useEffect(() => {
    if (cameraPreset === "orbit") {
      camera.position.set(3.8, 1.8, 4.2);
      if (controlsRef.current) {
        controlsRef.current.target.set(0, 0.7, 0);
        controlsRef.current.update();
      }
    } else if (cameraPreset === "chase") {
      camera.position.set(-4.6, 1.85, 0.0);
      if (controlsRef.current) {
        controlsRef.current.target.set(0.8, 0.75, 0);
        controlsRef.current.update();
      }
    } else if (cameraPreset === "side") {
      camera.position.set(1.15, 0.72, 2.35);
      if (controlsRef.current) {
        controlsRef.current.target.set(1.15, 0.65, 0.45);
        controlsRef.current.update();
      }
    }
  }, [cameraPreset, camera]);

  useFrame((_, delta) => {
    // Track FPS every 0.5s
    fpsFramesRef.current += 1;
    fpsClockRef.current += delta;
    if (fpsClockRef.current >= 0.5) {
      onFpsUpdate(Math.round(fpsFramesRef.current / fpsClockRef.current));
      fpsFramesRef.current = 0;
      fpsClockRef.current = 0;
    }

    if (!playback || !playback.time_s?.length) return;
    const n = playback.time_s.length;
    const dt = 0.01;
    const effDelta = delta * playbackSpeed;
    const speedMs = (speedKmh || 50) / 3.6;

    if (isPlaying) {
      timeIndexRef.current = (timeIndexRef.current + effDelta / dt) % n;
      onTimeTick(timeIndexRef.current);
      roadMap.offset.x += (speedMs * effDelta) / 2.2;
      roadRough.offset.x = roadMap.offset.x;
      scrollOffsetRef.current = (scrollOffsetRef.current + speedMs * effDelta) % ROADSIDE_SPACING;
    }

    const idxFloat = timeIndexRef.current;
    const interpAt = (arr: (number | null)[] | undefined, idxF: number) => {
      if (!arr) return 0;
      const clamped = ((idxF % n) + n) % n;
      const i0 = Math.floor(clamped);
      const i1 = (i0 + 1) % n;
      const frac = clamped - i0;
      const a = arr[i0] ?? 0;
      const b = arr[i1] ?? a;
      return a + frac * (b - a);
    };

    const zs = interpAt(playback.fused_body_disp, idxFloat) * exaggeration;
    const zuFront = interpAt(playback.fused_wheel_disp, idxFloat) * exaggeration;
    const rearOffset = -2.3 / Math.max(speedMs, 1.0) / dt;
    const zuRear = playback.fused_rear_wheel_disp
      ? interpAt(playback.fused_rear_wheel_disp, idxFloat) * exaggeration
      : interpAt(playback.fused_wheel_disp, idxFloat + rearOffset) * exaggeration;
    const rawSusp = interpAt(playback.raw_suspension_travel, idxFloat) * exaggeration;

    const pitch = playback.fused_pitch_rad
      ? THREE.MathUtils.clamp(interpAt(playback.fused_pitch_rad, idxFloat) * exaggeration, -0.25, 0.25)
      : THREE.MathUtils.clamp((zuFront - zuRear) * 0.18, -0.15, 0.15);

    if (bodyRef.current) {
      bodyRef.current.position.y = yBody0 + zs;
      bodyRef.current.rotation.z = pitch;
    }
    if (ghostBodyRef.current) {
      ghostBodyRef.current.position.y = yBody0 + zuFront + rawSusp;
      ghostBodyRef.current.rotation.z = pitch;
    }

    WHEEL_POSITIONS.forEach(([wx], i) => {
      const isFront = wx > 0;
      const zu = isFront ? zuFront : zuRear;
      const wheelY = yWheel0 + zu;

      const wg = wheelGroupRefs.current[i];
      if (wg) wg.position.y = wheelY;

      const ws = wheelSpinRefs.current[i];
      if (ws && isPlaying) {
        ws.rotation.z -= (speedMs / yWheel0) * effDelta;
      }

      const mountBottom = wheelY + 0.12;
      const mountTop = yBody0 + zs - 0.14 + (isFront ? 0.04 : -0.04);
      const span = Math.max(0.12, mountTop - mountBottom);

      const sp = springRefs.current[i];
      if (sp) {
        sp.position.y = mountBottom;
        sp.scale.y = span;
      }
      const dc = damperCylRefs.current[i];
      if (dc) dc.position.y = mountBottom + 0.14;
      const dr = damperRodRefs.current[i];
      if (dr) dr.position.y = mountTop - 0.14;
    });

    // Scroll roadside posts
    const totalLen = ROADSIDE_COUNT * ROADSIDE_SPACING;
    roadsideRefs.current.forEach((grp, i) => {
      if (!grp) return;
      const baseX = i * ROADSIDE_SPACING - totalLen / 2;
      let x = baseX - scrollOffsetRef.current;
      if (x < -totalLen / 2) x += totalLen;
      grp.position.x = x;
    });

    // Update road mesh displacement from real road profile
    if (roadGeoRef.current && playback.fused_road_elevation) {
      const posAttr = roadGeoRef.current.attributes.position;
      const roadArr = playback.fused_road_elevation;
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
      <color attach="background" args={["#060911"]} />
      <fog attach="fog" args={["#060911", 9, 26]} />

      {/* Offline procedural HDRI environment */}
      <Environment resolution={256}>
        <Lightformer form="rect" intensity={2.2} position={[0, 6, 0]} scale={[12, 3, 1]} rotation={[Math.PI / 2, 0, 0]} color="#e0f2fe" />
        <Lightformer form="rect" intensity={1.4} position={[6, 2, 5]} scale={[6, 2, 1]} color="#60a5fa" />
        <Lightformer form="rect" intensity={1.0} position={[-6, 2, -5]} scale={[6, 2, 1]} color="#818cf8" />
      </Environment>

      <ambientLight intensity={0.35} />
      <directionalLight
        position={[5, 9, 6]}
        intensity={1.6}
        castShadow
        shadow-mapSize={[1024, 1024]}
      />

      {/* Sculpted 4-Wheel Low-Poly Sedan Body (Fused) */}
      <group ref={bodyRef} position={[0, yBody0, 0]}>
        <mesh geometry={carBodyGeo} castShadow receiveShadow>
          <meshStandardMaterial color="#2563eb" metalness={0.72} roughness={0.22} />
        </mesh>
        {/* Cabin greenhouse */}
        <mesh position={[-0.08, 0.3, 0]} castShadow>
          <boxGeometry args={[1.45, 0.32, 1.38]} />
          <meshStandardMaterial color="#0b1220" metalness={0.9} roughness={0.1} />
        </mesh>
        {/* Headlights & Taillights */}
        <mesh position={[1.92, -0.02, 0]}>
          <boxGeometry args={[0.05, 0.08, 1.26]} />
          <meshStandardMaterial color="#e0f2fe" emissive="#bae6fd" emissiveIntensity={2.0} />
        </mesh>
        <mesh position={[-1.88, 0.05, 0]}>
          <boxGeometry args={[0.05, 0.08, 1.26]} />
          <meshStandardMaterial color="#ef4444" emissive="#dc2626" emissiveIntensity={1.8} />
        </mesh>
      </group>

      {/* Ghost Car Body (Raw Sensor Motion) */}
      {showGhost && (
        <group ref={ghostBodyRef} position={[0, yBody0, 0]}>
          <mesh geometry={carBodyGeo}>
            <meshStandardMaterial color="#f87171" transparent opacity={0.2} wireframe />
          </mesh>
        </group>
      )}

      {/* 4 Independent Wheels + Coil Springs + Dampers */}
      {WHEEL_POSITIONS.map(([wx, wz], i) => {
        const sideSign = wz > 0 ? 1 : -1;
        return (
          <React.Fragment key={i}>
            <mesh
              ref={(el) => (springRefs.current[i] = el)}
              geometry={springGeo}
              position={[wx - 0.09, yWheel0 + 0.12, wz * 0.85]}
              castShadow
            >
              <meshStandardMaterial color="#f59e0b" metalness={0.75} roughness={0.2} />
            </mesh>
            <mesh
              ref={(el) => (damperCylRefs.current[i] = el)}
              position={[wx + 0.09, yWheel0 + 0.26, wz * 0.85]}
              castShadow
            >
              <cylinderGeometry args={[0.036, 0.036, 0.34, 16]} />
              <meshStandardMaterial color="#475569" metalness={0.8} roughness={0.22} />
            </mesh>
            <mesh
              ref={(el) => (damperRodRefs.current[i] = el)}
              position={[wx + 0.09, yBody0 - 0.28, wz * 0.85]}
            >
              <cylinderGeometry args={[0.016, 0.016, 0.34, 14]} />
              <meshStandardMaterial color="#e2e8f0" metalness={0.95} roughness={0.1} />
            </mesh>

            <group ref={(el) => (wheelGroupRefs.current[i] = el)} position={[wx, yWheel0, wz]}>
              <group ref={(el) => (wheelSpinRefs.current[i] = el)}>
                <mesh rotation={[Math.PI / 2, 0, 0]} castShadow>
                  <cylinderGeometry args={[yWheel0, yWheel0, 0.24, 32]} />
                  <meshStandardMaterial color="#111827" roughness={0.88} metalness={0.08} />
                </mesh>
                <mesh rotation={[Math.PI / 2, 0, 0]}>
                  <cylinderGeometry args={[0.21, 0.21, 0.25, 20]} />
                  <meshStandardMaterial color="#94a3b8" metalness={0.9} roughness={0.16} />
                </mesh>
                {[0, 1, 2, 3, 4].map((s) => (
                  <mesh key={s} rotation={[0, 0, (s * Math.PI * 2) / 5]}>
                    <boxGeometry args={[0.04, 0.36, 0.26]} />
                    <meshStandardMaterial color="#cbd5e1" metalness={0.85} roughness={0.2} />
                  </mesh>
                ))}
              </group>
              <mesh position={[-0.1, 0.07, sideSign * 0.11]}>
                <boxGeometry args={[0.09, 0.12, 0.05]} />
                <meshStandardMaterial color="#ef4444" metalness={0.5} roughness={0.35} />
              </mesh>
            </group>
          </React.Fragment>
        );
      })}

      {/* PBR Asphalt Road Ribbon */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0, 0]} receiveShadow>
        <planeGeometry ref={roadGeoRef} args={[24, 3.2, roadSegments, 1]} />
        <meshStandardMaterial
          map={roadMap}
          roughnessMap={roadRough}
          roughness={0.85}
          metalness={0.05}
          side={THREE.DoubleSide}
        />
      </mesh>

      {/* Roadside Scrolling Poles & Lamps */}
      {Array.from({ length: ROADSIDE_COUNT }).map((_, i) => (
        <group
          key={i}
          ref={(el) => (roadsideRefs.current[i] = el)}
          position={[i * ROADSIDE_SPACING - (ROADSIDE_COUNT * ROADSIDE_SPACING) / 2, 0, -2.1]}
        >
          <mesh position={[0, 1.35, 0]} castShadow>
            <cylinderGeometry args={[0.045, 0.06, 2.7, 10]} />
            <meshStandardMaterial color="#475569" metalness={0.7} roughness={0.35} />
          </mesh>
          <mesh position={[0, 2.68, 0.25]}>
            <boxGeometry args={[0.14, 0.06, 0.5]} />
            <meshStandardMaterial color="#fef08a" emissive="#facc15" emissiveIntensity={1.6} />
          </mesh>
        </group>
      ))}

      <ContactShadows position={[0, -0.01, 0]} opacity={0.5} scale={10} blur={2.4} far={3} />
      <OrbitControls ref={controlsRef} makeDefault target={[0, 0.7, 0]} minDistance={1.8} maxDistance={11} />

      <EffectComposer enableNormalPass>
        <SSAO radius={0.35} intensity={14} luminanceInfluence={0.4} />
        <Bloom intensity={0.28} luminanceThreshold={0.85} mipmapBlur />
        <Vignette eskil={false} offset={0.2} darkness={0.42} />
      </EffectComposer>
    </>
  );
}
