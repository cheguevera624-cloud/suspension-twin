import { create } from "zustand";

export type AppMode = "playback" | "live";
export type QualityLevel = "low" | "high";
export type ThemeMode = "dark" | "studio";
export type RoadClass = "A" | "B" | "C" | "D" | "E";
export type DampingPreset = "soft" | "medium" | "firm";
export type CameraPreset = "orbit" | "chase" | "side" | "top";
export type RoadEventType = "none" | "bump" | "pothole";
export type RightTab = "overview" | "recommender" | "validation";

const THEME_STORAGE_KEY = "ridelab-theme";

function loadInitialTheme(): ThemeMode {
  if (typeof window === "undefined") return "dark";
  const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
  return saved === "studio" ? "studio" : "dark";
}

export function applyThemeToDom(theme: ThemeMode): void {
  if (typeof document === "undefined") return;
  const root = document.documentElement;
  if (theme === "studio") {
    root.classList.remove("dark");
    root.classList.add("theme-studio");
  } else {
    root.classList.add("dark");
    root.classList.remove("theme-studio");
  }
  if (typeof window !== "undefined") {
    window.localStorage.setItem(THEME_STORAGE_KEY, theme);
  }
}

export interface RideLabSliders {
  roadClass: RoadClass;
  speedKmh: number;
  sprungMassKg: number;
}

export interface RideLabState {
  mode: AppMode;
  scenarioId: string;
  playbackTime: number;
  playbackDuration: number;
  playing: boolean;
  speed: number;
  quality: QualityLevel;
  theme: ThemeMode;
  showFps: boolean;
  fps: number;
  leftPanelCollapsed: boolean;
  rightTab: RightTab;
  sliders: RideLabSliders;
  cameraPreset: CameraPreset;
  selectedDamping: DampingPreset;
  xrayMode: boolean;
  showRawGhost: boolean;
  showForceArrows: boolean;
  roadEvent: RoadEventType;
  eventNonce: number;

  setMode: (mode: AppMode) => void;
  setScenarioId: (scenarioId: string) => void;
  setPlaybackTime: (t: number) => void;
  setPlaybackDuration: (d: number) => void;
  setPlaying: (playing: boolean) => void;
  togglePlaying: () => void;
  setSpeed: (speed: number) => void;
  setQuality: (quality: QualityLevel) => void;
  toggleQuality: () => void;
  setTheme: (theme: ThemeMode) => void;
  toggleTheme: () => void;
  setShowFps: (show: boolean) => void;
  setFps: (fps: number) => void;
  setLeftPanelCollapsed: (collapsed: boolean) => void;
  setRightTab: (tab: RightTab) => void;
  setSlider: <K extends keyof RideLabSliders>(key: K, value: RideLabSliders[K]) => void;
  setCameraPreset: (preset: CameraPreset) => void;
  setSelectedDamping: (damping: DampingPreset) => void;
  toggleXrayMode: () => void;
  toggleShowRawGhost: () => void;
  toggleShowForceArrows: () => void;
  triggerRoadEvent: (event: RoadEventType) => void;
}

const initialTheme = loadInitialTheme();
applyThemeToDom(initialTheme);

export const useRideLabStore = create<RideLabState>((set) => ({
  mode: "playback",
  scenarioId: "scenario_0000",
  playbackTime: 0,
  playbackDuration: 5.0,
  playing: true,
  speed: 1.0,
  quality: "high",
  theme: initialTheme,
  showFps: true,
  fps: 60,
  leftPanelCollapsed: false,
  rightTab: "overview",
  sliders: {
    roadClass: "C",
    speedKmh: 60,
    sprungMassKg: 300,
  },
  cameraPreset: "orbit",
  selectedDamping: "medium",
  xrayMode: true,
  showRawGhost: true,
  showForceArrows: false,
  roadEvent: "none",
  eventNonce: 0,

  setMode: (mode) => set({ mode, playbackTime: 0 }),
  setScenarioId: (scenarioId) => set({ scenarioId, playbackTime: 0 }),
  setPlaybackTime: (playbackTime) => set({ playbackTime }),
  setPlaybackDuration: (playbackDuration) => set({ playbackDuration }),
  setPlaying: (playing) => set({ playing }),
  togglePlaying: () => set((s) => ({ playing: !s.playing })),
  setSpeed: (speed) => set({ speed }),
  setQuality: (quality) => set({ quality }),
  toggleQuality: () => set((s) => ({ quality: s.quality === "high" ? "low" : "high" })),
  setTheme: (theme) => {
    applyThemeToDom(theme);
    set({ theme });
  },
  toggleTheme: () =>
    set((s) => {
      const next: ThemeMode = s.theme === "dark" ? "studio" : "dark";
      applyThemeToDom(next);
      return { theme: next };
    }),
  setShowFps: (showFps) => set({ showFps }),
  setFps: (fps) => set({ fps }),
  setLeftPanelCollapsed: (leftPanelCollapsed) => set({ leftPanelCollapsed }),
  setRightTab: (rightTab) => set({ rightTab }),
  setSlider: (key, value) =>
    set((s) => ({
      sliders: { ...s.sliders, [key]: value },
    })),
  setCameraPreset: (cameraPreset) => set({ cameraPreset }),
  setSelectedDamping: (selectedDamping) => set({ selectedDamping }),
  toggleXrayMode: () => set((s) => ({ xrayMode: !s.xrayMode })),
  toggleShowRawGhost: () => set((s) => ({ showRawGhost: !s.showRawGhost })),
  toggleShowForceArrows: () => set((s) => ({ showForceArrows: !s.showForceArrows })),
  triggerRoadEvent: (roadEvent) =>
    set((s) => ({ roadEvent, eventNonce: s.eventNonce + 1 })),
}));
