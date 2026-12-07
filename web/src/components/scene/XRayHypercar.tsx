import React, { Component, Suspense, useEffect, useMemo, useRef } from "react";
import { ContactShadows, useGLTF } from "@react-three/drei";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { DAMPER_COLORS, sampleComfortColor } from "../../config/rideLabColors";
import type { DampingPreset, QualityLevel } from "../../store/useRideLabStore";
import type { RawGhostState } from "../../sim/interpolation";
import type { VehicleState } from "../../types/vehicleState";

const DRACO_DECODER_URL = "https://www.gstatic.com/draco/versioned/decoders/1.5.6/";
const CAR_GLB_URL = "/models/car.glb";

useGLTF.setDecoderPath(DRACO_DECODER_URL);

export interface XRayHypercarProps {
  vehicleStateRef: React.MutableRefObject<VehicleState>;
  ghostStateRef: React.MutableRefObject<RawGhostState>;
  selectedDamping: DampingPreset;
  xrayMode: boolean;
  showRawGhost: boolean;
  showForceArrows?: boolean;
  playing: boolean;
  quality?: QualityLevel;
  exaggeration?: number;
}

const DEFAULT_WHEEL_RADIUS = 0.32;
const DEFAULT_CORNERS: Array<{ id: string; x: number; z: number; side: number }> = [
  { id: "FL", x: 1.32, z: 0.86, side: 1 },
  { id: "FR", x: 1.32, z: -0.86, side: -1 },
  { id: "RL", x: -1.32, z: 0.88, side: 1 },
  { id: "RR", x: -1.32, z: -0.88, side: -1 },
];

function buildBodyGeometry(): THREE.BufferGeometry {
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

class GlbErrorBoundary extends Component<
  { fallback: React.ReactNode; children: React.ReactNode },
  { hasError: boolean }
> {
  constructor(props: { fallback: React.ReactNode; children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false };
  }

  static getDerivedStateFromError(): { hasError: boolean } {
    return { hasError: true };
  }

  componentDidCatch(err: Error): void {
    console.warn("[Ride Lab] Falling back to procedural hypercar:", err.message);
  }

  render(): React.ReactNode {
    if (this.state.hasError) {
      return this.props.fallback;
    }
    return this.props.children;
  }
}

interface WheelSplitInfo {
  id: string;
  pivotGroup: THREE.Group;
  center: THREE.Vector3;
  radius: number;
  side: number;
}

function GlbHypercar({
  vehicleStateRef,
  ghostStateRef,
  selectedDamping,
  xrayMode,
  showRawGhost,
  showForceArrows = false,
  playing,
  quality = "high",
  exaggeration = 6.0,
}: XRayHypercarProps) {
  const gltf = useGLTF(CAR_GLB_URL, DRACO_DECODER_URL);
  const helixGeo = useMemo(() => buildHelixGeometry(), []);
  const ghostGeo = useMemo(() => buildBodyGeometry(), []);
  const ghostEdgesGeo = useMemo(() => new THREE.EdgesGeometry(ghostGeo, 18), [ghostGeo]);

  useEffect(() => {
    return () => {
      helixGeo.dispose();
      ghostGeo.dispose();
      ghostEdgesGeo.dispose();
    };
  }, [helixGeo, ghostGeo, ghostEdgesGeo]);

  const {
    bodyGroup,
    wheels,
    paintMaterials,
    glassMaterials,
    brakeMaterials,
    detectedNodes,
  } = useMemo(() => {
    const cloned = gltf.scene.clone(true);
    const nodeNames: string[] = [];
    cloned.traverse((obj) => {
      if (obj.name) nodeNames.push(obj.name);
    });

    // Identify wheel objects by name first, fallback to position clusters
    const findWheelByName = (tag: string): THREE.Object3D | null => {
      let found: THREE.Object3D | null = null;
      cloned.traverse((obj) => {
        if (!found && obj.name.toLowerCase() === tag) {
          found = obj;
        }
      });
      return found;
    };

    const namedWheels: Array<{ id: string; obj: THREE.Object3D | null }> = [
      { id: "FL", obj: findWheelByName("wheel_fl") },
      { id: "FR", obj: findWheelByName("wheel_fr") },
      { id: "RL", obj: findWheelByName("wheel_rl") },
      { id: "RR", obj: findWheelByName("wheel_rr") },
    ];

    // Orient model to face +x using front vs rear wheel centers (or longest horizontal axis)
    const orientWrapper = new THREE.Group();
    orientWrapper.add(cloned);
    orientWrapper.updateMatrixWorld(true);

    if (namedWheels.every((w) => w.obj !== null)) {
      const boxCenter = (obj: THREE.Object3D) =>
        new THREE.Box3().setFromObject(obj).getCenter(new THREE.Vector3());
      const frontMid = boxCenter(namedWheels[0].obj!)
        .add(boxCenter(namedWheels[1].obj!))
        .multiplyScalar(0.5);
      const rearMid = boxCenter(namedWheels[2].obj!)
        .add(boxCenter(namedWheels[3].obj!))
        .multiplyScalar(0.5);
      const fwd = frontMid.sub(rearMid);
      const yawToPlusX = Math.atan2(fwd.z, fwd.x);
      orientWrapper.rotation.y = yawToPlusX;
      orientWrapper.updateMatrixWorld(true);
    } else {
      const box = new THREE.Box3().setFromObject(orientWrapper);
      const size = box.getSize(new THREE.Vector3());
      if (size.z > size.x) {
        orientWrapper.rotation.y = Math.PI / 2;
        orientWrapper.updateMatrixWorld(true);
      }
    }

    // Scale to 4.5 m length and place wheels on y = 0, centered on X and Z
    const normBox = new THREE.Box3().setFromObject(orientWrapper);
    const normSize = normBox.getSize(new THREE.Vector3());
    const scale = 4.5 / Math.max(normSize.x, 1e-3);
    orientWrapper.scale.setScalar(scale);
    orientWrapper.updateMatrixWorld(true);

    const scaledBox = new THREE.Box3().setFromObject(orientWrapper);
    const scaledCenter = scaledBox.getCenter(new THREE.Vector3());
    orientWrapper.position.set(-scaledCenter.x, -scaledBox.min.y, -scaledCenter.z);
    orientWrapper.updateMatrixWorld(true);

    // Upgrade paint & glass materials and enable shadows
    const paintMats: THREE.MeshPhysicalMaterial[] = [];
    const glassMats: THREE.Material[] = [];
    const brakeMats: THREE.MeshStandardMaterial[] = [];

    orientWrapper.traverse((obj) => {
      if (!(obj instanceof THREE.Mesh)) return;
      obj.castShadow = true;
      obj.receiveShadow = true;
      const n = obj.name.toLowerCase();
      const origMat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
      const origColor =
        origMat && "color" in origMat && origMat.color instanceof THREE.Color
          ? origMat.color.clone()
          : new THREE.Color("#1e293b");

      if (n.includes("body") || n === "blue" || n.includes("paint") || n.includes("yellow_trim")) {
        const phys = new THREE.MeshPhysicalMaterial({
          color: origColor,
          emissive: new THREE.Color("#38bdf8"),
          emissiveIntensity: 0.14,
          roughness: 0.16,
          metalness: 0.35,
          clearcoat: 1.0,
          clearcoatRoughness: 0.08,
          ior: 1.45,
          iridescence: 0.35,
          envMapIntensity: 1.35,
          transparent: true,
          opacity: 0.28,
        });
        obj.material = phys;
        paintMats.push(phys);
      } else if (n.includes("glass")) {
        const glass = new THREE.MeshPhysicalMaterial({
          color: new THREE.Color("#0b192c"),
          transmission: 0.55,
          roughness: 0.08,
          ior: 1.5,
          clearcoat: 1.0,
          transparent: true,
          opacity: 0.25,
        });
        obj.material = glass;
        glassMats.push(glass);
      } else if (n.includes("brake")) {
        const brk = new THREE.MeshStandardMaterial({
          color: new THREE.Color("#7f1d1d"),
          emissive: new THREE.Color("#ff3b30"),
          emissiveIntensity: 1.8,
          metalness: 0.65,
          roughness: 0.28,
        });
        obj.material = brk;
        brakeMats.push(brk);
      }
    });

    // Split into bodyGroup and 4 independent wheelGroups positioned at each wheel's world center
    const splitWheels: WheelSplitInfo[] = [];
    const wheelCandidates: Array<{ id: string; obj: THREE.Object3D }> = [];

    if (namedWheels.every((w) => w.obj !== null)) {
      namedWheels.forEach((w) => wheelCandidates.push({ id: w.id, obj: w.obj! }));
    } else {
      // Fallback: cluster meshes near the bottom with "wheel"/"tire"/"rim" in name
      const candidates: Array<{ obj: THREE.Object3D; center: THREE.Vector3 }> = [];
      orientWrapper.traverse((obj) => {
        const n = obj.name.toLowerCase();
        if (n.includes("wheel") || n.includes("tire")) {
          const c = new THREE.Box3().setFromObject(obj).getCenter(new THREE.Vector3());
          candidates.push({ obj, center: c });
        }
      });
      candidates.slice(0, 4).forEach((c) => {
        const id = `${c.center.x >= 0 ? "F" : "R"}${c.center.z >= 0 ? "L" : "R"}`;
        wheelCandidates.push({ id, obj: c.obj });
      });
    }

    const orderIds = ["FL", "FR", "RL", "RR"];
    wheelCandidates.sort((a, b) => orderIds.indexOf(a.id) - orderIds.indexOf(b.id));

    wheelCandidates.forEach(({ id, obj }) => {
      const wBox = new THREE.Box3().setFromObject(obj);
      const wCenter = wBox.getCenter(new THREE.Vector3());
      const wSize = wBox.getSize(new THREE.Vector3());
      const radius = Math.max(0.24, wSize.y * 0.5);

      const pivotGroup = new THREE.Group();
      pivotGroup.name = `pivot_${id}`;
      pivotGroup.position.copy(wCenter);

      // Attach preserving world transform, then parent to pivotGroup
      pivotGroup.attach(obj);

      splitWheels.push({
        id,
        pivotGroup,
        center: wCenter.clone(),
        radius,
        side: wCenter.z >= 0 ? 1 : -1,
      });
    });

    return {
      bodyGroup: orientWrapper,
      wheels: splitWheels,
      paintMaterials: paintMats,
      glassMaterials: glassMats,
      brakeMaterials: brakeMats,
      detectedNodes: nodeNames,
    };
  }, [gltf]);

  useEffect(() => {
    return () => {
      paintMaterials.forEach((m) => m.dispose());
      glassMaterials.forEach((m) => m.dispose());
      brakeMaterials.forEach((m) => m.dispose());
    };
  }, [paintMaterials, glassMaterials, brakeMaterials]);

  useEffect(() => {
    console.info("[Ride Lab] Loaded car.glb detected nodes:", detectedNodes);
    console.info(
      "[Ride Lab] Split wheel groups:",
      wheels.map((w) => ({
        id: w.id,
        center: [w.center.x.toFixed(2), w.center.y.toFixed(2), w.center.z.toFixed(2)],
        radius: w.radius.toFixed(3),
      }))
    );
  }, [detectedNodes, wheels]);

  const chassisRef = useRef<THREE.Group | null>(null);
  const ghostRef = useRef<THREE.Group | null>(null);
  const haloRef = useRef<THREE.Mesh | null>(null);
  const haloMatRef = useRef<THREE.MeshBasicMaterial | null>(null);
  const springRefs = useRef<Array<THREE.Mesh | null>>([]);
  const rodRefs = useRef<Array<THREE.Mesh | null>>([]);
  const springArrowRefs = useRef<Array<THREE.Group | null>>([]);
  const damperArrowRefs = useRef<Array<THREE.Group | null>>([]);

  const smoothedAw = useRef<number>(0.42);
  const targetColor = useMemo(() => new THREE.Color(), []);
  const pulseTimeRef = useRef<number>(0);

  const damperColor = DAMPER_COLORS[selectedDamping];

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const st = vehicleStateRef.current;
    const gh = ghostStateRef.current;
    const speedMs = playing ? st.vehicleSpeed / 3.6 : 0;
    pulseTimeRef.current += dt;

    // Smooth paint emissive comfort tint & X-ray opacity
    smoothedAw.current = THREE.MathUtils.damp(smoothedAw.current, st.aw, 5.0, dt);
    sampleComfortColor(smoothedAw.current, targetColor);
    const targetOpacity = xrayMode ? 0.28 : 0.96;
    paintMaterials.forEach((mat) => {
      mat.emissive.lerp(targetColor, Math.min(1, dt * 6));
      mat.opacity = THREE.MathUtils.damp(mat.opacity, targetOpacity, 7, dt);
    });
    glassMaterials.forEach((mat) => {
      mat.opacity = THREE.MathUtils.damp(mat.opacity, xrayMode ? 0.22 : 0.55, 7, dt);
    });

    const heave = THREE.MathUtils.clamp(st.heave * exaggeration, -0.25, 0.35);
    const pitch = THREE.MathUtils.clamp(st.pitch * exaggeration * 0.5, -0.18, 0.18);
    const roll = THREE.MathUtils.clamp(st.roll * exaggeration * 0.5, -0.14, 0.14);

    if (chassisRef.current) {
      chassisRef.current.position.y = heave;
      chassisRef.current.rotation.z = pitch;
      chassisRef.current.rotation.x = roll;
    }

    if (ghostRef.current) {
      ghostRef.current.visible = showRawGhost;
      ghostRef.current.position.y = THREE.MathUtils.clamp(gh.heave * exaggeration, -0.35, 0.45);
      ghostRef.current.rotation.z = pitch * 0.85;
    }

    if (haloRef.current && haloMatRef.current) {
      const sigma = st.sigma ?? 0.005;
      const baseScale = 1.0 + Math.min(0.45, sigma * 18.0) + (st.isDropout ? 0.16 : 0.0);
      const pulse = 1.0 + Math.sin(pulseTimeRef.current * (st.isDropout ? 7.0 : 3.2)) * 0.035;
      haloRef.current.scale.set(baseScale * pulse, baseScale * pulse, 1);
      haloRef.current.position.y = 0.05 + heave * 0.3;
      haloMatRef.current.color.set(st.isDropout ? "#f59e0b" : "#22d3ee");
      haloMatRef.current.opacity = st.isDropout ? 0.65 : 0.36;
    }

    wheels.forEach((w, idx) => {
      const hop = THREE.MathUtils.clamp((st.wheelHop[idx] ?? 0) * exaggeration, -0.16, 0.22);
      w.pivotGroup.position.y = w.center.y + hop;
      w.pivotGroup.rotation.z -= (speedMs / w.radius) * dt;

      const cornerChassisY = w.center.y + 0.3 + heave + w.center.x * pitch - w.center.z * roll;
      const wheelTopY = w.center.y + hop + 0.02;
      const springLen = Math.max(0.12, cornerChassisY - wheelTopY);

      const springMesh = springRefs.current[idx];
      if (springMesh) {
        springMesh.position.y = wheelTopY;
        springMesh.scale.y = springLen;
      }
      const rodMesh = rodRefs.current[idx];
      if (rodMesh) {
        rodMesh.position.y = wheelTopY + springLen * 0.5;
      }

      // Optional Force Arrows on spring & damper
      const spArrow = springArrowRefs.current[idx];
      if (spArrow) {
        spArrow.visible = showForceArrows;
        if (showForceArrows) {
          const comp = (st.springLength[idx] ?? 0.34) - 0.34;
          const mag = THREE.MathUtils.clamp(Math.abs(comp) * 35.0, 0.25, 2.2);
          spArrow.scale.set(1, mag, 1);
          spArrow.rotation.z = comp <= 0 ? 0 : Math.PI;
          spArrow.position.y = wheelTopY + springLen * 0.5;
        }
      }
      const dmArrow = damperArrowRefs.current[idx];
      if (dmArrow) {
        dmArrow.visible = showForceArrows;
        if (showForceArrows) {
          const dVel = st.damperVelocity[idx] ?? 0;
          const mag = THREE.MathUtils.clamp(Math.abs(dVel) * 3.5, 0.25, 2.2);
          dmArrow.scale.set(1, mag, 1);
          dmArrow.rotation.z = dVel <= 0 ? 0 : Math.PI;
          dmArrow.position.y = wheelTopY + springLen * 0.5;
        }
      }
    });

    const meanHop =
      (Math.abs(st.wheelHop[0]) +
        Math.abs(st.wheelHop[1]) +
        Math.abs(st.wheelHop[2]) +
        Math.abs(st.wheelHop[3])) *
      0.25;
    brakeMaterials.forEach((bm) => {
      bm.emissiveIntensity = 1.5 + Math.min(2.5, meanHop * exaggeration * 22.0);
    });
  });

  return (
    <group>
      {/* Contact Shadows */}
      <ContactShadows
        position={[0, 0.005, 0]}
        opacity={0.55}
        scale={8.5}
        blur={2.1}
        far={2.2}
        resolution={quality === "high" ? 512 : 256}
        frames={quality === "high" ? undefined : 1}
      />

      {/* Uncertainty Halo Ring */}
      <mesh ref={haloRef} rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.05, 0]}>
        <ringGeometry args={[2.35, 2.48, 64]} />
        <meshBasicMaterial
          ref={haloMatRef}
          color="#22d3ee"
          transparent
          opacity={0.36}
          side={THREE.DoubleSide}
        />
      </mesh>

      {/* Raw Sensor Ghost Car (Amber Wireframe) */}
      <group ref={ghostRef} visible={showRawGhost} position={[0, 0, 0.02]}>
        <lineSegments geometry={ghostEdgesGeo}>
          <lineBasicMaterial color="#f59e0b" transparent opacity={0.42} />
        </lineSegments>
      </group>

      {/* GLB Body Group */}
      <group ref={chassisRef}>
        <primitive object={bodyGroup} />
      </group>

      {/* GLB 4 Independent Wheel Groups + X-Ray Suspension Overlay */}
      {wheels.map((w, idx) => (
        <group key={w.id}>
          <primitive object={w.pivotGroup} />

          {/* Helical Coil Spring */}
          <mesh
            ref={(el) => {
              springRefs.current[idx] = el;
            }}
            position={[w.center.x, w.center.y, w.center.z * 0.72]}
            geometry={helixGeo}
          >
            <meshStandardMaterial color="#e2e8f0" metalness={0.85} roughness={0.2} />
          </mesh>

          {/* Damper Outer Tube */}
          <mesh position={[w.center.x - 0.08, w.center.y + 0.22, w.center.z * 0.72]}>
            <cylinderGeometry args={[0.028, 0.028, 0.22, 12]} />
            <meshStandardMaterial
              color={damperColor}
              emissive={damperColor}
              emissiveIntensity={0.55}
              metalness={0.6}
              roughness={0.25}
            />
          </mesh>

          {/* Damper Sliding Rod */}
          <mesh
            ref={(el) => {
              rodRefs.current[idx] = el;
            }}
            position={[w.center.x - 0.08, w.center.y + 0.1, w.center.z * 0.72]}
          >
            <cylinderGeometry args={[0.013, 0.013, 0.24, 10]} />
            <meshStandardMaterial color="#cbd5e1" metalness={0.9} roughness={0.15} />
          </mesh>

          {/* Upper & Lower Control Arms */}
          <mesh position={[w.center.x, w.center.y + 0.1, w.center.z * 0.56]} rotation={[w.side * 0.08, 0, 0]}>
            <boxGeometry args={[0.09, 0.022, 0.44]} />
            <meshStandardMaterial color="#475569" metalness={0.7} roughness={0.35} />
          </mesh>
          <mesh position={[w.center.x, w.center.y - 0.02, w.center.z * 0.56]} rotation={[-w.side * 0.05, 0, 0]}>
            <boxGeometry args={[0.11, 0.026, 0.48]} />
            <meshStandardMaterial color="#334155" metalness={0.7} roughness={0.35} />
          </mesh>

          {/* Spring Force Arrow */}
          <group
            ref={(el) => {
              springArrowRefs.current[idx] = el;
            }}
            visible={showForceArrows}
            position={[w.center.x + 0.07, w.center.y + 0.16, w.center.z * 0.72]}
          >
            <mesh position={[0, 0.08, 0]}>
              <cylinderGeometry args={[0.008, 0.008, 0.16, 8]} />
              <meshBasicMaterial color="#38bdf8" toneMapped={false} />
            </mesh>
            <mesh position={[0, 0.18, 0]}>
              <coneGeometry args={[0.022, 0.05, 8]} />
              <meshBasicMaterial color="#38bdf8" toneMapped={false} />
            </mesh>
          </group>

          {/* Damper Force Arrow */}
          <group
            ref={(el) => {
              damperArrowRefs.current[idx] = el;
            }}
            visible={showForceArrows}
            position={[w.center.x - 0.15, w.center.y + 0.16, w.center.z * 0.72]}
          >
            <mesh position={[0, 0.08, 0]}>
              <cylinderGeometry args={[0.008, 0.008, 0.16, 8]} />
              <meshBasicMaterial color={damperColor} toneMapped={false} />
            </mesh>
            <mesh position={[0, 0.18, 0]}>
              <coneGeometry args={[0.022, 0.05, 8]} />
              <meshBasicMaterial color={damperColor} toneMapped={false} />
            </mesh>
          </group>
        </group>
      ))}
    </group>
  );
}

function ProceduralHypercarFallback({
  vehicleStateRef,
  ghostStateRef,
  selectedDamping,
  xrayMode,
  showRawGhost,
  playing,
  exaggeration = 6.0,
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
    return mat;
  }, []);

  useEffect(() => () => bodyMat.dispose(), [bodyMat]);

  const chassisRef = useRef<THREE.Group | null>(null);
  const ghostRef = useRef<THREE.Group | null>(null);
  const wheelRefs = useRef<Array<THREE.Group | null>>([]);
  const spinRefs = useRef<Array<THREE.Group | null>>([]);
  const springRefs = useRef<Array<THREE.Mesh | null>>([]);
  const rodRefs = useRef<Array<THREE.Mesh | null>>([]);
  const springArrowRefs = useRef<Array<THREE.Group | null>>([]);
  const damperArrowRefs = useRef<Array<THREE.Group | null>>([]);
  const smoothedAw = useRef<number>(0.42);
  const targetColor = useMemo(() => new THREE.Color(), []);
  const damperColor = DAMPER_COLORS[selectedDamping];

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const st = vehicleStateRef.current;
    const gh = ghostStateRef.current;
    const speedMs = playing ? st.vehicleSpeed / 3.6 : 0;

    smoothedAw.current = THREE.MathUtils.damp(smoothedAw.current, st.aw, 5.0, dt);
    sampleComfortColor(smoothedAw.current, targetColor);
    bodyMat.emissive.lerp(targetColor, Math.min(1, dt * 6));
    bodyMat.opacity = THREE.MathUtils.damp(bodyMat.opacity, xrayMode ? 0.25 : 0.82, 7, dt);

    const heave = THREE.MathUtils.clamp(st.heave * exaggeration, -0.25, 0.35);
    const pitch = THREE.MathUtils.clamp(st.pitch * exaggeration * 0.5, -0.18, 0.18);
    const roll = THREE.MathUtils.clamp(st.roll * exaggeration * 0.5, -0.14, 0.14);

    if (chassisRef.current) {
      chassisRef.current.position.y = heave;
      chassisRef.current.rotation.z = pitch;
      chassisRef.current.rotation.x = roll;
    }
    if (ghostRef.current) {
      ghostRef.current.visible = showRawGhost;
      ghostRef.current.position.y = THREE.MathUtils.clamp(gh.heave * exaggeration, -0.35, 0.45);
      ghostRef.current.rotation.z = pitch * 0.85;
    }

    const spinStep = (speedMs / DEFAULT_WHEEL_RADIUS) * dt;
    DEFAULT_CORNERS.forEach((c, idx) => {
      const hop = THREE.MathUtils.clamp(st.wheelHop[idx] * exaggeration, -0.16, 0.22);
      const wheelGrp = wheelRefs.current[idx];
      if (wheelGrp) wheelGrp.position.y = DEFAULT_WHEEL_RADIUS + hop;
      const spinGrp = spinRefs.current[idx];
      if (spinGrp) spinGrp.rotation.z -= spinStep;

      const cornerChassisY = 0.56 + heave + c.x * pitch - c.z * roll;
      const wheelTopY = DEFAULT_WHEEL_RADIUS + hop + 0.02;
      const springLen = Math.max(0.14, cornerChassisY - wheelTopY);
      const springMesh = springRefs.current[idx];
      if (springMesh) {
        springMesh.position.y = wheelTopY;
        springMesh.scale.y = springLen;
      }
      const rodMesh = rodRefs.current[idx];
      if (rodMesh) rodMesh.position.y = wheelTopY + springLen * 0.5;
    });
  });

  return (
    <group>
      <group ref={ghostRef} visible={showRawGhost} position={[0, 0, 0.02]}>
        <lineSegments geometry={bodyEdgesGeo}>
          <lineBasicMaterial color="#f59e0b" transparent opacity={0.42} />
        </lineSegments>
      </group>
      <group ref={chassisRef}>
        <mesh geometry={bodyGeo} material={bodyMat} castShadow receiveShadow />
        <lineSegments geometry={bodyEdgesGeo}>
          <lineBasicMaterial color="#22d3ee" transparent opacity={0.35} />
        </lineSegments>
      </group>
      {DEFAULT_CORNERS.map((c, idx) => (
        <group key={c.id}>
          <mesh
            ref={(el) => {
              springRefs.current[idx] = el;
            }}
            position={[c.x, 0.34, c.z * 0.72]}
            geometry={helixGeo}
          >
            <meshStandardMaterial color="#e2e8f0" metalness={0.85} roughness={0.2} />
          </mesh>
          <mesh position={[c.x - 0.08, 0.5, c.z * 0.72]}>
            <cylinderGeometry args={[0.028, 0.028, 0.22, 12]} />
            <meshStandardMaterial color={damperColor} emissive={damperColor} emissiveIntensity={0.45} />
          </mesh>
          <mesh
            ref={(el) => {
              rodRefs.current[idx] = el;
            }}
            position={[c.x - 0.08, 0.38, c.z * 0.72]}
          >
            <cylinderGeometry args={[0.013, 0.013, 0.24, 10]} />
            <meshStandardMaterial color="#cbd5e1" metalness={0.9} roughness={0.15} />
          </mesh>
          <group
            ref={(el) => {
              wheelRefs.current[idx] = el;
            }}
            position={[c.x, DEFAULT_WHEEL_RADIUS, c.z]}
          >
            <group
              ref={(el) => {
                spinRefs.current[idx] = el;
              }}
            >
              <mesh rotation={[Math.PI / 2, 0, 0]} castShadow>
                <cylinderGeometry args={[DEFAULT_WHEEL_RADIUS, DEFAULT_WHEEL_RADIUS, 0.24, 24]} />
                <meshStandardMaterial color="#0f172a" roughness={0.85} />
              </mesh>
            </group>
          </group>
        </group>
      ))}
    </group>
  );
}

export default function XRayHypercar(props: XRayHypercarProps) {
  const fallback = <ProceduralHypercarFallback {...props} />;
  return (
    <GlbErrorBoundary fallback={fallback}>
      <Suspense fallback={fallback}>
        <GlbHypercar {...props} />
      </Suspense>
    </GlbErrorBoundary>
  );
}
