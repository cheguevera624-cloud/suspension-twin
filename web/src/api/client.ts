import type { DampingPreset, RoadClass } from "../store/useRideLabStore";

export const API_BASE_URL: string =
  import.meta.env.VITE_API_URL?.replace(/\/+$/, "") || "http://127.0.0.1:8000";

export interface ScenarioMeta {
  scenario_id: string;
  road_class: RoadClass;
  speed_kmh: number;
  sprung_mass_kg: number;
  damping_setting: DampingPreset;
  aw_true: number;
  comfort_class?: string;
  supported: boolean;
}

export interface PlaybackResponse {
  scenario_id: string;
  sample_rate_hz: number;
  time_s: number[];
  raw_body_acc: Array<number | null>;
  processed_body_acc: Array<number | null>;
  fused_body_acc: number[];
  raw_suspension_travel: Array<number | null>;
  processed_suspension_travel: Array<number | null>;
  fused_suspension_travel: number[];
  fused_body_disp: number[];
  fused_wheel_disp: number[];
  fused_road_elevation: number[];
  fused_road_std: number[];
  true_road_elevation: number[];
  twin_body_acc: number[];
  dropout_mask?: boolean[];
  anomaly_mask?: boolean[];
}

export interface PredictRequest {
  road_class: RoadClass;
  speed_kmh: number;
  sprung_mass_kg: number;
  damping_setting: DampingPreset;
}

export interface ShapFeatureContribution {
  feature: string;
  value: number;
}

export interface PredictResponse {
  road_class: RoadClass;
  speed_kmh: number;
  sprung_mass_kg: number;
  damping_setting: DampingPreset;
  aw_pred: number;
  ci_lower: number;
  ci_upper: number;
  sigma: number;
  supported: boolean;
  maha_dist: number;
  comfort_class: string;
  shap_base_value?: number;
  shap_top?: ShapFeatureContribution[];
}

export interface RecommendRequest {
  road_class: RoadClass;
  speed_kmh: number;
  sprung_mass_kg: number;
}

export interface RecommendOption {
  damping_setting: DampingPreset;
  aw_pred: number;
  ci_lower: number;
  ci_upper: number;
  sigma: number;
  supported: boolean;
  maha_dist: number;
  comfort_class: string;
}

export interface RecommendResponse {
  road_class: RoadClass;
  speed_kmh: number;
  sprung_mass_kg: number;
  recommended_damping: DampingPreset;
  supported: boolean;
  options: RecommendOption[];
}

export interface ValidationResponse {
  metrics_summary: Array<Record<string, string | number | null>>;
  phase6_summary: Array<Record<string, string | number | null>>;
  ablation_summary: Array<Record<string, string | number | null>>;
  recommender_accuracy: number;
  recommender_count: number;
}

export class ApiClientError extends Error {
  readonly status?: number;
  constructor(message: string, status?: number) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE_URL}${path}`, init);
  if (!res.ok) {
    throw new ApiClientError(`API ${path} failed with HTTP ${res.status}`, res.status);
  }
  return (await res.json()) as T;
}

export function fetchScenarios(signal?: AbortSignal): Promise<ScenarioMeta[]> {
  return requestJson<ScenarioMeta[]>("/scenarios", { signal });
}

export function fetchPlayback(
  scenarioId: string,
  signal?: AbortSignal
): Promise<PlaybackResponse> {
  return requestJson<PlaybackResponse>(`/playback/${encodeURIComponent(scenarioId)}`, {
    signal,
  });
}

export function postPredict(
  payload: PredictRequest,
  signal?: AbortSignal
): Promise<PredictResponse> {
  return requestJson<PredictResponse>("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
}

export function postRecommend(
  payload: RecommendRequest,
  signal?: AbortSignal
): Promise<RecommendResponse> {
  return requestJson<RecommendResponse>("/recommend", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
}

export function fetchValidation(signal?: AbortSignal): Promise<ValidationResponse> {
  return requestJson<ValidationResponse>("/validation", { signal });
}
