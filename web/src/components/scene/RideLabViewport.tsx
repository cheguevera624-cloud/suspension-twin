import React, { useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Eye } from "lucide-react";
import * as THREE from "three";
import type { ScenarioMeta } from "../../api/client";
import { useRideLabStore } from "../../store/useRideLabStore";
import CameraRig from "./CameraRig";
import RoadEnvironment from "./RoadEnvironment";
import XRayHypercar from "./XRayHypercar";

function FpsMonitor() {
  const setFps = useRideLabStore((s) => s.setFps);
  const frames = useRef(0);
  const elapsed = useRef(0);

  useFrame((_, delta) => {
    frames.current += 1;
    elapsed.current += delta;
    if (elapsed.current >= 0.5) {
      setFps(Math.round(frames.current / elapsed.current));
      frames.current = 0;
      elapsed.current = 0;
    }
  });

  return null;
}

interface RideLabViewportProps {
  activeScenario?: ScenarioMeta;
  awLive?: number;
}

export default function RideLabViewport({ activeScenario, awLive }: RideLabViewportProps) {
  const {
    mode,
    sliders,
    showFps,
    fps,
    cameraPreset,
    quality,
    theme,
    selectedDamping,
    xrayMode,
    toggleXrayMode,
    playing,
  } = useRideLabStore();

  const speedReadout =
    mode === "playback" && activeScenario ? activeScenario.speed_kmh : sliders.speedKmh;
  const roadReadout =
    mode === "playback" && activeScenario ? activeScenario.road_class : sliders.roadClass;
  const awReadout =
    awLive ?? (mode === "playback" && activeScenario ? activeScenario.aw_true : 0.42);
  const dampingReadout =
    mode === "playback" && activeScenario ? activeScenario.damping_setting : selectedDamping;

  return (
    <section
      aria-label="3D Ride Lab Viewport"
      className="rl-panel relative w-full h-full min-h-[380px] flex-1 overflow-hidden"
    >
      {/* Top-left HUD */}
      <div className="absolute top-3 left-3 flex flex-wrap items-center gap-2 z-10 pointer-events-none">
        <div className="rl-panel px-3 py-1.5 flex items-center gap-2 text-xs">
          <span className="text-[var(--rl-muted)]">Speed</span>
          <span className="font-mono font-semibold text-cyanTwin">
            {speedReadout.toFixed(0)} km/h
          </span>
        </div>
        <div className="rl-panel px-3 py-1.5 text-xs font-mono">
          Road <span className="font-semibold text-amberSensor">Class {roadReadout}</span>
        </div>
        <div className="rl-panel px-3 py-1.5 text-xs font-mono">
          aw <span className="font-semibold text-comfortGreen">{awReadout.toFixed(3)} m/s²</span>
        </div>
      </div>

      {/* Top-right HUD */}
      <div className="absolute top-3 right-3 flex items-center gap-2 z-10">
        <button
          type="button"
          onClick={toggleXrayMode}
          aria-label="Toggle X-ray shell"
          aria-pressed={xrayMode}
          className={`rl-panel px-2.5 py-1 text-[11px] font-mono flex items-center gap-1.5 transition ${
            xrayMode ? "border-cyanTwin/60 text-cyanTwin" : "text-[var(--rl-muted)]"
          }`}
        >
          <Eye className="h-3.5 w-3.5" />
          <span>X-ray</span>
        </button>
        {showFps && (
          <div className="rl-panel px-2.5 py-1 text-[11px] font-mono text-cyanTwin pointer-events-none">
            {fps} FPS
          </div>
        )}
        <div className="rl-panel px-2.5 py-1 text-[11px] font-mono text-[var(--rl-muted)] uppercase pointer-events-none">
          {cameraPreset} · {quality}
        </div>
      </div>

      {/* Explicit 100% height container for R3F Canvas */}
      <div className="w-full h-full">
        <Canvas
          dpr={[1, 2]}
          shadows={quality === "high"}
          camera={{ position: [4.1, 1.85, 4.3], fov: 44, near: 0.1, far: 120 }}
          gl={{
            antialias: true,
            toneMapping: THREE.ACESFilmicToneMapping,
            outputColorSpace: THREE.SRGBColorSpace,
          }}
          style={{ width: "100%", height: "100%", display: "block" }}
        >
          <FpsMonitor />
          <RoadEnvironment
            theme={theme}
            quality={quality}
            speedKmh={speedReadout}
            playing={playing}
          />
          <XRayHypercar
            speedKmh={speedReadout}
            selectedDamping={dampingReadout}
            xrayMode={xrayMode}
            playing={playing}
            aw={awReadout}
          />
          <CameraRig preset={cameraPreset} />
        </Canvas>
      </div>

      {/* Bottom-left subtle hint */}
      <div className="absolute bottom-3 left-3 rl-panel px-2.5 py-1 text-[11px] text-[var(--rl-muted)] pointer-events-none z-10">
        Drag to orbit · Scroll to zoom · {xrayMode ? "X-ray 25% shell" : "Solid glass shell"}
      </div>
    </section>
  );
}
