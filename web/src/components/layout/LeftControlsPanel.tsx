import React from "react";
import { ChevronLeft, ChevronRight, SlidersHorizontal, Zap } from "lucide-react";
import {
  useRideLabStore,
  type CameraPreset,
  type DampingPreset,
  type RoadClass,
} from "../../store/useRideLabStore";

const ROAD_CLASSES: RoadClass[] = ["A", "B", "C", "D", "E"];
const DAMPING_PRESETS: DampingPreset[] = ["soft", "medium", "firm"];
const CAMERA_PRESETS: Array<{ id: CameraPreset; label: string }> = [
  { id: "orbit", label: "Orbit" },
  { id: "chase", label: "Chase" },
  { id: "side", label: "Side" },
  { id: "top", label: "Top" },
];

export default function LeftControlsPanel() {
  const {
    leftPanelCollapsed,
    setLeftPanelCollapsed,
    sliders,
    setSlider,
    selectedDamping,
    setSelectedDamping,
    cameraPreset,
    setCameraPreset,
    roadEvent,
    triggerRoadEvent,
  } = useRideLabStore();

  if (leftPanelCollapsed) {
    return (
      <aside className="rl-panel p-2 flex flex-col items-center justify-start gap-2 w-11 shrink-0">
        <button
          type="button"
          onClick={() => setLeftPanelCollapsed(false)}
          aria-label="Expand controls panel"
          className="rl-surface p-1.5 hover:border-cyanTwin/50 transition"
        >
          <ChevronRight className="h-4 w-4" />
        </button>
        <SlidersHorizontal className="h-4 w-4 text-[var(--rl-muted)] mt-2" />
      </aside>
    );
  }

  return (
    <aside className="rl-panel p-4 flex flex-col gap-4 w-full lg:w-[300px] shrink-0 overflow-y-auto rounded-t-2xl lg:rounded-[12px] max-h-[60vh] lg:max-h-none">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="h-4 w-4 text-cyanTwin" />
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--rl-muted)]">
            Vehicle & Road
          </h2>
        </div>
        <button
          type="button"
          onClick={() => setLeftPanelCollapsed(true)}
          aria-label="Collapse controls panel"
          className="hidden lg:inline-flex rl-surface p-1 hover:border-cyanTwin/50 transition"
        >
          <ChevronLeft className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Road Class A-E */}
      <div className="rl-surface p-3 flex flex-col gap-2">
        <div className="flex justify-between text-xs">
          <span className="text-[var(--rl-muted)]">ISO 8608 Road Class</span>
          <span className="font-mono font-semibold text-cyanTwin">Class {sliders.roadClass}</span>
        </div>
        <input
          type="range"
          aria-label="Road class"
          min={0}
          max={4}
          step={1}
          value={ROAD_CLASSES.indexOf(sliders.roadClass)}
          onChange={(e) => setSlider("roadClass", ROAD_CLASSES[Number(e.target.value)])}
          className="w-full accent-cyanTwin"
        />
        <div className="flex justify-between text-[10px] font-mono text-[var(--rl-muted)]">
          {ROAD_CLASSES.map((rc) => (
            <span key={rc}>{rc}</span>
          ))}
        </div>
      </div>

      {/* Speed 20-120 km/h */}
      <div className="rl-surface p-3 flex flex-col gap-2">
        <div className="flex justify-between text-xs">
          <span className="text-[var(--rl-muted)]">Vehicle Speed</span>
          <span className="font-mono font-semibold">{sliders.speedKmh} km/h</span>
        </div>
        <input
          type="range"
          aria-label="Vehicle speed"
          min={20}
          max={120}
          step={1}
          value={sliders.speedKmh}
          onChange={(e) => setSlider("speedKmh", Number(e.target.value))}
          className="w-full accent-cyanTwin"
        />
      </div>

      {/* Load 250-400 kg */}
      <div className="rl-surface p-3 flex flex-col gap-2">
        <div className="flex justify-between text-xs">
          <span className="text-[var(--rl-muted)]">Quarter-Car Load</span>
          <span className="font-mono font-semibold">{sliders.sprungMassKg} kg</span>
        </div>
        <input
          type="range"
          aria-label="Sprung mass load"
          min={250}
          max={400}
          step={5}
          value={sliders.sprungMassKg}
          onChange={(e) => setSlider("sprungMassKg", Number(e.target.value))}
          className="w-full accent-cyanTwin"
        />
      </div>

      {/* Damping segmented control */}
      <div className="rl-surface p-3 flex flex-col gap-2">
        <span className="text-xs text-[var(--rl-muted)]">Damper Preset</span>
        <div className="grid grid-cols-3 gap-1" role="group" aria-label="Damping preset">
          {DAMPING_PRESETS.map((preset) => (
            <button
              key={preset}
              type="button"
              onClick={() => setSelectedDamping(preset)}
              className={`py-1.5 rounded-md text-xs font-medium capitalize transition ${
                selectedDamping === preset
                  ? "bg-cyanTwin text-slate-950 font-semibold"
                  : "bg-slate-500/10 text-[var(--rl-muted)] hover:text-[var(--rl-text)]"
              }`}
            >
              {preset}
            </button>
          ))}
        </div>
      </div>

      {/* Road Events */}
      <div className="rl-surface p-3 flex flex-col gap-2">
        <div className="flex justify-between items-center text-xs">
          <span className="text-[var(--rl-muted)] flex items-center gap-1">
            <Zap className="h-3.5 w-3.5 text-amberSensor" />
            Road Impulse
          </span>
          <span className="font-mono text-[11px] uppercase text-[var(--rl-muted)]">
            {roadEvent}
          </span>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            onClick={() => triggerRoadEvent("bump")}
            className="py-1.5 px-2 rounded-lg text-xs font-medium border border-amberSensor/40 bg-amberSensor/10 text-amberSensor hover:bg-amberSensor/20 transition"
          >
            Speed bump
          </button>
          <button
            type="button"
            onClick={() => triggerRoadEvent("pothole")}
            className="py-1.5 px-2 rounded-lg text-xs font-medium border border-comfortRed/40 bg-comfortRed/10 text-comfortRed hover:bg-comfortRed/20 transition"
          >
            Pothole
          </button>
        </div>
      </div>

      {/* Camera Presets */}
      <div className="rl-surface p-3 flex flex-col gap-2">
        <span className="text-xs text-[var(--rl-muted)]">Camera Preset</span>
        <div className="grid grid-cols-2 gap-1.5" role="group" aria-label="Camera presets">
          {CAMERA_PRESETS.map((c) => (
            <button
              key={c.id}
              type="button"
              onClick={() => setCameraPreset(c.id)}
              className={`py-1.5 rounded-md text-xs font-medium transition ${
                cameraPreset === c.id
                  ? "bg-cyanTwin/20 text-cyanTwin border border-cyanTwin/50"
                  : "bg-slate-500/10 text-[var(--rl-muted)] hover:text-[var(--rl-text)]"
              }`}
            >
              {c.label}
            </button>
          ))}
        </div>
      </div>
    </aside>
  );
}
