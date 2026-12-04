import React, { useEffect, useRef } from "react";
import { OrbitControls } from "@react-three/drei";
import { useThree } from "@react-three/fiber";
import gsap from "gsap";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import type { CameraPreset } from "../../store/useRideLabStore";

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
}

export default function CameraRig({ preset }: CameraRigProps) {
  const { camera } = useThree();
  const controlsRef = useRef<OrbitControlsImpl | null>(null);

  useEffect(() => {
    const view = PRESET_VIEWS[preset];
    gsap.killTweensOf(camera.position);
    gsap.to(camera.position, {
      x: view.pos[0],
      y: view.pos[1],
      z: view.pos[2],
      duration: 0.75,
      ease: "power3.out",
      onUpdate: () => controlsRef.current?.update(),
    });

    if (controlsRef.current) {
      gsap.killTweensOf(controlsRef.current.target);
      gsap.to(controlsRef.current.target, {
        x: view.target[0],
        y: view.target[1],
        z: view.target[2],
        duration: 0.75,
        ease: "power3.out",
        onUpdate: () => controlsRef.current?.update(),
      });
    }
  }, [preset, camera]);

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
