import React from "react";
import { Box } from "lucide-react";
import type { ScenarioMeta } from "../../api/client";
import { useRideLabStore } from "../../store/useRideLabStore";

interface ViewportPlaceholderProps {
  activeScenario?: ScenarioMeta;
}

export default function ViewportPlaceholder({ activeScenario }: ViewportPlaceholderProps) {
  const { mode, sliders, showFps, fps, cameraPreset, quality, selectedDamping } =
    useRideLabStore();

  const speedReadout =
    mode === "playback" && activeScenario ? activeScenario.speed_kmh : sliders.speedKmh;
  const roadReadout =
    mode === "playback" && activeScenario ? activeScenario.road_class : sliders.roadClass;
  const awReadout =
    mode === "playback" && activeScenario ? activeScenario.aw_true : 0.42;

  return (
    <section
      aria-label="3D Ride Lab Viewport"
      className="rl-panel relative flex-1 min-h-[340px] lg:min-h-0 overflow-hidden flex items-center justify-center"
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
      <div className="absolute top-3 right-3 flex items-center gap-2 z-10 pointer-events-none">
        {showFps && (
          <div className="rl-panel px-2.5 py-1 text-[11px] font-mono text-cyanTwin">
            {fps} FPS
          </div>
        )}
        <div className="rl-panel px-2.5 py-1 text-[11px] font-mono text-[var(--rl-muted)] uppercase">
          {cameraPreset} · {quality}
        </div>
      </div>

      {/* Stage 1 3D Scene Placeholder */}
      <div className="flex flex-col items-center text-center px-6 py-8 max-w-md gap-3">
        <div className="h-14 w-14 rounded-2xl bg-cyanTwin/10 border border-cyanTwin/30 flex items-center justify-center text-cyanTwin">
          <Box className="h-7 w-7" />
        </div>
        <div className="text-sm font-semibold">
          3D Viewport Ready (Stage 2 Scene + Stage 3 X-Ray Hypercar)
        </div>
        <p className="text-xs text-[var(--rl-muted)] leading-relaxed">
          Mode: <span className="font-mono text-cyanTwin">{mode}</span> · Damping:{" "}
          <span className="font-mono">{selectedDamping}</span> · Camera:{" "}
          <span className="font-mono">{cameraPreset}</span>
        </p>
      </div>
    </section>
  );
}
