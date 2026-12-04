import * as THREE from "three";
import type { DampingPreset } from "../store/useRideLabStore";

export const DAMPER_COLORS: Record<DampingPreset, string> = {
  soft: "#22d3ee",
  medium: "#8b5cf6",
  firm: "#ec4899",
};

export const COMFORT_STOPS: Array<{ aw: number; color: THREE.Color }> = [
  { aw: 0.25, color: new THREE.Color("#38bdf8") }, // blue
  { aw: 0.55, color: new THREE.Color("#22c55e") }, // green
  { aw: 1.0, color: new THREE.Color("#f59e0b") }, // amber
  { aw: 1.8, color: new THREE.Color("#ef4444") }, // red
];

export function sampleComfortColor(aw: number, target: THREE.Color): THREE.Color {
  if (aw <= COMFORT_STOPS[0].aw) {
    return target.copy(COMFORT_STOPS[0].color);
  }
  for (let i = 1; i < COMFORT_STOPS.length; i += 1) {
    const prev = COMFORT_STOPS[i - 1];
    const curr = COMFORT_STOPS[i];
    if (aw <= curr.aw) {
      const t = (aw - prev.aw) / Math.max(curr.aw - prev.aw, 1e-4);
      return target.copy(prev.color).lerp(curr.color, t);
    }
  }
  return target.copy(COMFORT_STOPS[COMFORT_STOPS.length - 1].color);
}
