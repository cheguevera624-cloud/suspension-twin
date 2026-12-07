import React, { useEffect, useMemo, useRef, useState } from "react";
import { useProgress } from "@react-three/drei";
import { Canvas, useFrame } from "@react-three/fiber";
import { ArrowUpDown, ExternalLink, Eye, Ghost } from "lucide-react";
import * as THREE from "three";
import type { PlaybackResponse, ScenarioMeta } from "../../api/client";
import { usePrefersReducedMotion } from "../../hooks/usePrefersReducedMotion";
import {
  buildVehicleStateAtTime,
  type LiveOrPlaybackData,
  type RawGhostState,
} from "../../sim/interpolation";
import { useRideLabStore } from "../../store/useRideLabStore";
import type { VehicleState } from "../../types/vehicleState";
import CameraRig from "./CameraRig";
import MotionEffects from "./MotionEffects";
import PostProcessingEffects from "./PostProcessingEffects";
import RoadEnvironment from "./RoadEnvironment";
import XRayHypercar from "./XRayHypercar";

function isWebGLAvailable(): boolean {
  if (typeof document === "undefined") return false;
  try {
    const canvas = document.createElement("canvas");
    return Boolean(
      window.WebGLRenderingContext &&
        (canvas.getContext("webgl2") || canvas.getContext("webgl"))
    );
  } catch {
    return false;
  }
}

function LoadingOverlay() {
  const { active, progress } = useProgress();
  if (!active) return null;
  return (
    <div
      className="absolute inset-0 z-30 flex flex-col items-center justify-center bg-[#0b1220]/90 backdrop-blur-sm gap-3"
      role="status"
      aria-live="polite"
    >
      <div className="text-xs font-mono text-cyanTwin tracking-wider uppercase">
        Loading Ride Lab 3D Assets… {Math.round(progress)}%
      </div>
      <div className="w-56 h-1.5 rounded-full bg-slate-800 overflow-hidden">
        <div
          className="h-full bg-cyanTwin transition-all duration-150"
          style={{ width: `${Math.min(100, Math.max(5, progress))}%` }}
        />
      </div>
    </div>
  );
}

interface SimulationDriverProps {
  series: LiveOrPlaybackData | PlaybackResponse | null;
  speedKmh: number;
  awFallback: number;
  supported: boolean;
  vehicleStateRef: React.MutableRefObject<VehicleState>;
  ghostStateRef: React.MutableRefObject<RawGhostState>;
}

function SimulationDriver({
  series,
  speedKmh,
  awFallback,
  supported,
  vehicleStateRef,
  ghostStateRef,
}: SimulationDriverProps) {
  const setFps = useRideLabStore((s) => s.setFps);
  const frames = useRef(0);
  const elapsed = useRef(0);
  const uiSyncElapsed = useRef(0);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
    const state = useRideLabStore.getState();

    frames.current += 1;
    elapsed.current += dt;
    if (elapsed.current >= 0.5) {
      setFps(Math.round(frames.current / elapsed.current));
      frames.current = 0;
      elapsed.current = 0;
    }

    let curT = state.playbackTime;
    if (state.playing) {
      const dur = Math.max(state.playbackDuration, 0.5);
      curT = (curT + dt * state.speed) % dur;
      uiSyncElapsed.current += dt;
      if (uiSyncElapsed.current >= 0.04) {
        state.setPlaybackTime(curT);
        uiSyncElapsed.current = 0;
      } else {
        useRideLabStore.setState({ playbackTime: curT });
      }
    }

    const { vehicle, ghost } = buildVehicleStateAtTime(
      series,
      curT,
      speedKmh,
      awFallback,
      supported
    );
    vehicleStateRef.current = vehicle;
    ghostStateRef.current = ghost;
  });

  return null;
}

interface RideLabViewportProps {
  activeScenario?: ScenarioMeta;
  series: LiveOrPlaybackData | PlaybackResponse | null;
  awLive?: number;
  supported?: boolean;
  introActive?: boolean;
  onIntroComplete?: () => void;
}

export default function RideLabViewport({
  activeScenario,
  series,
  awLive,
  supported = true,
  introActive = false,
  onIntroComplete,
}: RideLabViewportProps) {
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
    showRawGhost,
    toggleShowRawGhost,
    showForceArrows,
    toggleShowForceArrows,
    playing,
    eventNonce,
  } = useRideLabStore();

  const reducedMotion = usePrefersReducedMotion();
  const webglSupported = useMemo(() => isWebGLAvailable(), []);
  const [contextLost, setContextLost] = useState(false);

  useEffect(() => {
    if (!webglSupported) {
      onIntroComplete?.();
    }
  }, [webglSupported, onIntroComplete]);

  const speedReadout =
    mode === "playback" && activeScenario ? activeScenario.speed_kmh : sliders.speedKmh;
  const roadReadout =
    mode === "playback" && activeScenario ? activeScenario.road_class : sliders.roadClass;
  const awReadout =
    awLive ?? (mode === "playback" && activeScenario ? activeScenario.aw_true : 0);
  const dampingReadout =
    mode === "playback" && activeScenario ? activeScenario.damping_setting : selectedDamping;

  const vehicleStateRef = useRef<VehicleState>({
    heave: 0,
    pitch: 0,
    roll: 0,
    wheelHop: [0, 0, 0, 0],
    springLength: [0.34, 0.34, 0.34, 0.34],
    damperVelocity: [0, 0, 0, 0],
    vehicleSpeed: speedReadout,
    aw: awReadout,
    supported,
    sigma: 0.005,
    isDropout: false,
    isAnomaly: false,
  });

  const ghostStateRef = useRef<RawGhostState>({
    heave: 0,
    wheelHop: 0,
    isDropout: false,
  });

  if (!webglSupported || contextLost) {
    return (
      <section
        aria-label="3D Ride Lab Viewport Fallback"
        className="rl-panel relative w-full h-full min-h-[380px] flex-1 flex flex-col items-center justify-center p-6 text-center gap-3"
      >
        <div className="text-sm font-semibold">WebGL 3D Viewport Unavailable</div>
        <p className="text-xs text-[var(--rl-muted)] max-w-md">
          Your browser or GPU environment does not support WebGL2/WebGL. The telemetry, comfort
          predictions, and uPlot charts remain active, or you can open the Streamlit dashboard.
        </p>
        <a
          href="http://localhost:8501"
          target="_blank"
          rel="noreferrer"
          className="px-3 py-1.5 rounded-lg bg-cyanTwin text-slate-950 text-xs font-semibold inline-flex items-center gap-1.5"
        >
          Open Streamlit Dashboard
          <ExternalLink className="h-3.5 w-3.5" />
        </a>
      </section>
    );
  }

  return (
    <section
      aria-label="3D Ride Lab Viewport"
      className="rl-panel relative w-full h-full min-h-[380px] flex-1 overflow-hidden"
    >
      <LoadingOverlay />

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
      <div className="absolute top-3 right-3 flex flex-wrap items-center gap-2 z-10">
        {mode === "playback" && (
          <button
            type="button"
            onClick={toggleShowRawGhost}
            aria-label="Toggle raw ghost car"
            aria-pressed={showRawGhost}
            className={`rl-panel px-2.5 py-1 text-[11px] font-mono flex items-center gap-1.5 transition ${
              showRawGhost ? "border-amberSensor/60 text-amberSensor" : "text-[var(--rl-muted)]"
            }`}
          >
            <Ghost className="h-3.5 w-3.5" />
            <span>Show raw ghost</span>
          </button>
        )}
        <button
          type="button"
          onClick={toggleShowForceArrows}
          aria-label="Toggle force arrows"
          aria-pressed={showForceArrows}
          className={`rl-panel px-2.5 py-1 text-[11px] font-mono flex items-center gap-1.5 transition ${
            showForceArrows ? "border-cyanTwin/60 text-cyanTwin" : "text-[var(--rl-muted)]"
          }`}
        >
          <ArrowUpDown className="h-3.5 w-3.5" />
          <span>Force arrows</span>
        </button>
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
          onCreated={({ gl }) => {
            gl.domElement.addEventListener("webglcontextlost", (e) => {
              e.preventDefault();
              setContextLost(true);
            });
          }}
          style={{ width: "100%", height: "100%", display: "block" }}
        >
          <SimulationDriver
            series={series}
            speedKmh={speedReadout}
            awFallback={awReadout}
            supported={supported}
            vehicleStateRef={vehicleStateRef}
            ghostStateRef={ghostStateRef}
          />
          <RoadEnvironment
            theme={theme}
            quality={quality}
            speedKmh={speedReadout}
            playing={playing}
          />
          <XRayHypercar
            vehicleStateRef={vehicleStateRef}
            ghostStateRef={ghostStateRef}
            selectedDamping={dampingReadout}
            xrayMode={xrayMode}
            showRawGhost={mode === "playback" && showRawGhost}
            showForceArrows={showForceArrows}
            playing={playing}
            quality={quality}
          />
          <MotionEffects
            vehicleStateRef={vehicleStateRef}
            quality={quality}
            playing={playing}
            eventNonce={eventNonce}
            reducedMotion={reducedMotion}
          />
          <CameraRig
            preset={cameraPreset}
            vehicleStateRef={vehicleStateRef}
            eventNonce={eventNonce}
            reducedMotion={reducedMotion}
            introActive={introActive}
            onIntroComplete={onIntroComplete}
          />
          <PostProcessingEffects
            quality={quality}
            cameraPreset={cameraPreset}
            speedKmh={speedReadout}
          />
        </Canvas>
      </div>

      <div className="absolute bottom-3 left-3 rl-panel px-2.5 py-1 text-[11px] text-[var(--rl-muted)] pointer-events-none z-10">
        {introActive
          ? "Intro flying in… click or press any key to skip"
          : "Cyan = Fused Twin · Amber Wireframe = Raw Ghost · Ring = Kalman σ"}
      </div>
    </section>
  );
}
