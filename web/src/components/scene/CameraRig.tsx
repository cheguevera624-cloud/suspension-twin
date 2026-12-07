import React, { useEffect, useRef } from "react";
import { OrbitControls } from "@react-three/drei";
import { useFrame, useThree } from "@react-three/fiber";
import gsap from "gsap";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import type { CameraPreset } from "../../store/useRideLabStore";
import type { VehicleState } from "../../types/vehicleState";

const PRESET_VIEWS: Record<
  CameraPreset,
  { pos: [number, number, number]; target: [number, number, number] }
> = {
  orbit: { pos: [4.1, 1.85, 4.3], target: [0.0, 0.52, 0.0] },
  chase: { pos: [-4.9, 1.55, 0.0], target: [1.1, 0.52, 0.0] },
  side: { pos: [0.1, 0.72, 4.1], target: [0.1, 0.48, 0.0] },
  top: { pos: [0.0, 6.2, 0.05], target: [0.0, 0.4, 0.0] },
};

interface CameraRigProps {
  preset: CameraPreset;
  vehicleStateRef: React.MutableRefObject<VehicleState>;
  eventNonce: number;
  reducedMotion: boolean;
  introActive?: boolean;
  onIntroComplete?: () => void;
}

export default function CameraRig({
  preset,
  vehicleStateRef,
  eventNonce,
  reducedMotion,
  introActive = false,
  onIntroComplete,
}: CameraRigProps) {
  const { camera } = useThree();
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const shakeTimerRef = useRef<number>(0);
  const shakeAmpRef = useRef<number>(0);
  const prevOffsetRef = useRef<THREE.Vector3>(new THREE.Vector3());
  const introDoneRef = useRef<boolean>(false);

  useEffect(() => {
    if (introDoneRef.current) return;
    if (!introActive || reducedMotion) {
      const view = PRESET_VIEWS[preset];
      camera.position.set(...view.pos);
      if (controlsRef.current) {
        controlsRef.current.target.set(...view.target);
        controlsRef.current.update();
      }
      introDoneRef.current = true;
      onIntroComplete?.();
      return;
    }

    // 2.8s cinematic fly-in from above
    camera.position.set(0.0, 10.5, 9.2);
    if (controlsRef.current) {
      controlsRef.current.target.set(0, 0.4, 0);
      controlsRef.current.update();
    }
    const view = PRESET_VIEWS[preset];
    const tl = gsap.timeline({
      onComplete: () => {
        introDoneRef.current = true;
        onIntroComplete?.();
      },
    });
    tl.to(camera.position, {
      x: view.pos[0],
      y: view.pos[1],
      z: view.pos[2],
      duration: 2.8,
      ease: "power3.inOut",
      onUpdate: () => controlsRef.current?.update(),
    });
    return () => {
      tl.kill();
    };
  }, [introActive, reducedMotion]);

  useEffect(() => {
    if (eventNonce > 0 && !reducedMotion) {
      shakeTimerRef.current = 0.4;
      shakeAmpRef.current = 0.075;
    }
  }, [eventNonce, reducedMotion]);

  useEffect(() => {
    if (!introDoneRef.current && introActive && !reducedMotion) return;
    const view = PRESET_VIEWS[preset];
    gsap.killTweensOf(camera.position);
    gsap.to(camera.position, {
      x: view.pos[0],
      y: view.pos[1],
      z: view.pos[2],
      duration: reducedMotion ? 0.01 : 0.75,
      ease: "power3.out",
      onUpdate: () => controlsRef.current?.update(),
    });

    if (controlsRef.current) {
      gsap.killTweensOf(controlsRef.current.target);
      gsap.to(controlsRef.current.target, {
        x: view.target[0],
        y: view.target[1],
        z: view.target[2],
        duration: reducedMotion ? 0.01 : 0.75,
        ease: "power3.out",
        onUpdate: () => controlsRef.current?.update(),
      });
    }
  }, [preset, camera, reducedMotion]);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const st = vehicleStateRef.current;

    // Speed-dependent FOV widening (44 deg -> up to 51 deg)
    if (camera instanceof THREE.PerspectiveCamera) {
      const speedNorm = THREE.MathUtils.clamp((st.vehicleSpeed - 20) / 100, 0, 1);
      const targetFov = reducedMotion ? 44 : 44 + speedNorm * 7.0;
      if (Math.abs(camera.fov - targetFov) > 0.05) {
        camera.fov = THREE.MathUtils.damp(camera.fov, targetFov, 4.5, dt);
        camera.updateProjectionMatrix();
      }
    }

    // Remove previous frame's shake offset before applying new one
    camera.position.sub(prevOffsetRef.current);
    prevOffsetRef.current.set(0, 0, 0);

    // Trigger subtle shake on high wheel-hop impacts
    const maxHop = Math.max(
      Math.abs(st.wheelHop[0]),
      Math.abs(st.wheelHop[1]),
      Math.abs(st.wheelHop[2]),
      Math.abs(st.wheelHop[3])
    );
    if (!reducedMotion && maxHop > 0.025 && shakeTimerRef.current <= 0) {
      shakeTimerRef.current = 0.4;
      shakeAmpRef.current = Math.min(0.08, maxHop * 1.4);
    }

    // 400 ms decaying camera shake
    if (!reducedMotion && shakeTimerRef.current > 0) {
      shakeTimerRef.current = Math.max(0, shakeTimerRef.current - dt);
      const decay = shakeTimerRef.current / 0.4;
      const amp = shakeAmpRef.current * decay * decay;
      prevOffsetRef.current.set(
        (Math.random() - 0.5) * amp,
        (Math.random() - 0.5) * amp * 1.3,
        (Math.random() - 0.5) * amp
      );
      camera.position.add(prevOffsetRef.current);
    }
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.07}
      minDistance={2.2}
      maxDistance={12}
      maxPolarAngle={Math.PI * 0.485}
    />
  );
}
