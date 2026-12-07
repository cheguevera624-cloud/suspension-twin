import React, { useMemo } from "react";
import {
  Bloom,
  ChromaticAberration,
  DepthOfField,
  EffectComposer,
  Vignette,
} from "@react-three/postprocessing";
import { BlendFunction } from "postprocessing";
import * as THREE from "three";
import type { CameraPreset, QualityLevel } from "../../store/useRideLabStore";

interface PostProcessingEffectsProps {
  quality: QualityLevel;
  cameraPreset: CameraPreset;
  speedKmh: number;
}

export default function PostProcessingEffects({
  quality,
  cameraPreset,
  speedKmh,
}: PostProcessingEffectsProps) {
  const caOffset = useMemo(() => {
    const t = Math.max(0, Math.min(1, (speedKmh - 50) / 70));
    const v = 0.00025 + t * 0.0011;
    return new THREE.Vector2(v, v * 0.5);
  }, [speedKmh]);

  // Low quality disables all postprocessing effects
  if (quality === "low") {
    return null;
  }

  return (
    <EffectComposer multisampling={0}>
      <Bloom
        mipmapBlur
        luminanceThreshold={1.05}
        luminanceSmoothing={0.25}
        intensity={0.65}
      />
      <ChromaticAberration
        blendFunction={BlendFunction.NORMAL}
        offset={caOffset}
        radialModulation={false}
        modulationOffset={0.15}
      />
      <Vignette eskil={false} offset={0.22} darkness={0.42} />
      {cameraPreset === "orbit" ? (
        <DepthOfField focusDistance={0.02} focalLength={0.045} bokehScale={1.4} />
      ) : (
        <></>
      )}
    </EffectComposer>
  );
}
