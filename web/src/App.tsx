import React, { useEffect, useMemo, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import QuarterCarScene, { type PlaybackSeries } from "./components/QuarterCarScene";
import SyncedCharts from "./components/SyncedCharts.jsx";
import ComfortGauge from "./components/ComfortGauge.jsx";
import ValidationTab from "./components/ValidationTab.jsx";
import { SIM_CONFIG, type DampingSetting, type RoadClass } from "./sim/config";
import { generateIso8608Profile } from "./sim/road";
import { buildQuarterCarParams, simulateQuarterCarRK4, type QuarterCarResult } from "./sim/quarterCar";
import { comfortClass, weightedRms } from "./sim/iso2631";

const API_BASE: string = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

interface ScenarioMeta {
  scenario_id: string;
  road_class: RoadClass;
  speed_kmh: number;
  sprung_mass_kg: number;
  damping_setting: DampingSetting;
  aw_true: number;
  supported: boolean;
}

interface PredictionResult {
  aw_pred: number;
  ci_lower: number;
  ci_upper: number;
  supported: boolean;
  comfort_class: string;
}

interface RecommendationResult {
  recommended_damping: DampingSetting;
  supported: boolean;
  options: Array<PredictionResult & { damping_setting: DampingSetting }>;
}

function downsampleTo100Hz(simResult: QuarterCarResult): PlaybackSeries {
  const step = 10;
  const nOut = Math.floor(simResult.timeS.length / step);
  const time_s = new Array<number>(nOut);
  const fused_body_acc = new Array<number>(nOut);
  const fused_suspension_travel = new Array<number>(nOut);
  const fused_body_disp = new Array<number>(nOut);
  const fused_wheel_disp = new Array<number>(nOut);
  const fused_road_elevation = new Array<number>(nOut);

  for (let i = 0; i < nOut; i++) {
    const k = i * step;
    time_s[i] = simResult.timeS[k];
    fused_body_acc[i] = simResult.bodyAccMs2[k];
    fused_suspension_travel[i] = simResult.suspensionTravelM[k];
    fused_body_disp[i] = simResult.zS[k];
    fused_wheel_disp[i] = simResult.zU[k];
    fused_road_elevation[i] = simResult.roadElevationM[k];
  }
  return {
    time_s,
    fused_body_acc,
    fused_suspension_travel,
    fused_body_disp,
    fused_wheel_disp,
    fused_road_elevation,
  };
}

export default function App() {
  const [activeTab, setActiveTab] = useState<"twin" | "validation">("twin");
  const [mode, setMode] = useState<"api" | "live">("api");
  const [scenarios, setScenarios] = useState<ScenarioMeta[]>([]);
  const [selectedId, setSelectedId] = useState<string>("scenario_0000");
  const [apiPlayback, setApiPlayback] = useState<PlaybackSeries | null>(null);
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1.0);
  const [exaggeration, setExaggeration] = useState<number>(10);
  const [currentIdx, setCurrentIdx] = useState<number>(0);
  const [error, setError] = useState<string>("");
  const timeIndexRef = useRef<number>(0);

  const [roadClass, setRoadClass] = useState<RoadClass>("C");
  const [speedKmh, setSpeedKmh] = useState<number>(60);
  const [sprungMassKg, setSprungMassKg] = useState<number>(300);
  const [dampingSetting, setDampingSetting] = useState<DampingSetting>("medium");

  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [recommendation, setRecommendation] = useState<RecommendationResult | null>(null);

  useEffect(() => {
    fetch(`${API_BASE}/scenarios`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data: ScenarioMeta[]) => {
        setScenarios(data);
        if (data.length > 0 && !data.some((s) => s.scenario_id === selectedId)) {
          setSelectedId(data[0].scenario_id);
        }
        setError("");
      })
      .catch((err: Error) => {
        if (mode === "api") {
          setError(`Could not load scenarios from ${API_BASE}: ${err.message}`);
        }
      });
  }, [mode]);

  useEffect(() => {
    if (mode !== "api" || !selectedId) return;
    fetch(`${API_BASE}/playback/${selectedId}`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data: PlaybackSeries) => {
        setApiPlayback(data);
        timeIndexRef.current = 0;
        setCurrentIdx(0);
        setError("");
      })
      .catch((err: Error) => {
        setError(`Could not load playback for ${selectedId}: ${err.message}`);
      });
  }, [mode, selectedId]);

  const activeScenario = scenarios.find((s) => s.scenario_id === selectedId);
  const queryRoad: RoadClass = mode === "live" ? roadClass : activeScenario?.road_class ?? "C";
  const querySpeed: number = mode === "live" ? speedKmh : activeScenario?.speed_kmh ?? 60;
  const queryMass: number = mode === "live" ? sprungMassKg : activeScenario?.sprung_mass_kg ?? 300;
  const queryDamping: DampingSetting =
    mode === "live" ? dampingSetting : activeScenario?.damping_setting ?? "medium";

  useEffect(() => {
    fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        road_class: queryRoad,
        speed_kmh: querySpeed,
        sprung_mass_kg: queryMass,
        damping_setting: queryDamping,
      }),
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((d: PredictionResult | null) => d && setPrediction(d))
      .catch(() => {});

    fetch(`${API_BASE}/recommend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        road_class: queryRoad,
        speed_kmh: querySpeed,
        sprung_mass_kg: queryMass,
      }),
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((d: RecommendationResult | null) => d && setRecommendation(d))
      .catch(() => {});
  }, [queryRoad, querySpeed, queryMass, queryDamping]);

  const liveSim = useMemo(() => {
    const road = generateIso8608Profile(
      roadClass,
      speedKmh,
      SIM_CONFIG.durationS,
      SIM_CONFIG.sampleRateHz,
      SIM_CONFIG.seed
    );
    const params = buildQuarterCarParams(sprungMassKg, dampingSetting);
    const sim = simulateQuarterCarRK4(road.timeS, road.zR, road.zRDot, params);
    const aw = weightedRms(sim.bodyAccMs2, SIM_CONFIG.sampleRateHz);
    return {
      playback: downsampleTo100Hz(sim),
      aw,
      isoClass: comfortClass(aw),
    };
  }, [roadClass, speedKmh, sprungMassKg, dampingSetting]);

  const playback = mode === "live" ? liveSim.playback : apiPlayback;
  const totalSamples = playback?.time_s?.length || 500;
  const idx = Math.min(Math.floor(currentIdx), totalSamples - 1);
  const curTime = playback?.time_s?.[idx] ?? 0;
  const isSupported = prediction ? prediction.supported : activeScenario?.supported ?? true;

  const handleScrub = (e: React.ChangeEvent<HTMLInputElement>) => {
    const val = Number(e.target.value);
    timeIndexRef.current = val;
    setCurrentIdx(val);
  };

  return (
    <div className="layout">
      <aside className="sidebar">
        <div>
          <h1>Suspension Digital Twin</h1>
          <p className="subtitle">3D Quarter-Car, Uncertainty & Recommender</p>
        </div>

        <div className="tab-bar">
          <button
            className={`tab-btn ${activeTab === "twin" ? "active" : ""}`}
            onClick={() => setActiveTab("twin")}
          >
            3D Twin
          </button>
          <button
            className={`tab-btn ${activeTab === "validation" ? "active" : ""}`}
            onClick={() => setActiveTab("validation")}
          >
            Validation
          </button>
        </div>

        {activeTab === "twin" && (
          <>
            <div className="card">
              <div className="label">
                <span>Data Source</span>
              </div>
              <select
                value={mode}
                onChange={(e) => {
                  setMode(e.target.value as "api" | "live");
                  setError("");
                }}
              >
                <option value="api">FastAPI Playback (Raw vs Fused vs Twin)</option>
                <option value="live">Live Browser Sim (1 kHz TS)</option>
              </select>
            </div>

            {error && <div className="error-banner">{error}</div>}

            {mode === "live" ? (
              <div className="card">
                <div className="label">
                  <span>Road Class (ISO 8608)</span>
                  <span>Class {roadClass}</span>
                </div>
                <select value={roadClass} onChange={(e) => setRoadClass(e.target.value as RoadClass)}>
                  {(["A", "B", "C", "D", "E"] as RoadClass[]).map((rc) => (
                    <option key={rc} value={rc}>
                      Class {rc}
                    </option>
                  ))}
                </select>

                <div className="label">
                  <span>Vehicle Speed</span>
                  <span>{speedKmh} km/h</span>
                </div>
                <input
                  type="range"
                  min={20}
                  max={100}
                  step={1}
                  value={speedKmh}
                  onChange={(e) => setSpeedKmh(Number(e.target.value))}
                />

                <div className="label">
                  <span>Load (Sprung Mass)</span>
                  <span>{sprungMassKg} kg</span>
                </div>
                <input
                  type="range"
                  min={250}
                  max={400}
                  step={5}
                  value={sprungMassKg}
                  onChange={(e) => setSprungMassKg(Number(e.target.value))}
                />

                <div className="label">
                  <span>Damping Preset</span>
                  <span>{dampingSetting}</span>
                </div>
                <select
                  value={dampingSetting}
                  onChange={(e) => setDampingSetting(e.target.value as DampingSetting)}
                >
                  <option value="soft">soft (1000 Ns/m)</option>
                  <option value="medium">medium (1800 Ns/m)</option>
                  <option value="firm">firm (2800 Ns/m)</option>
                </select>
              </div>
            ) : (
              <div className="card">
                <div className="label">
                  <span>Scenario</span>
                  <span className={`badge ${isSupported ? "supported" : "unsupported"}`}>
                    {isSupported ? "Supported" : "Unsupported"}
                  </span>
                </div>
                <select value={selectedId} onChange={(e) => setSelectedId(e.target.value)}>
                  {scenarios.length === 0 ? (
                    <option value="scenario_0000">scenario_0000</option>
                  ) : (
                    scenarios.map((s) => (
                      <option key={s.scenario_id} value={s.scenario_id}>
                        {s.scenario_id} | {s.road_class} | {s.speed_kmh.toFixed(0)} km/h | {s.damping_setting}
                      </option>
                    ))
                  )}
                </select>
              </div>
            )}

            <ComfortGauge prediction={prediction} />

            {recommendation && (
              <div className="card">
                <div className="label">
                  <span>Damping Recommender (UCB)</span>
                  <strong>{recommendation.recommended_damping}</strong>
                </div>
                {recommendation.options.map((opt) => (
                  <div
                    key={opt.damping_setting}
                    className={`rec-row ${
                      opt.damping_setting === recommendation.recommended_damping ? "best" : ""
                    }`}
                  >
                    <span>
                      <strong>{opt.damping_setting}</strong>
                    </span>
                    <span>
                      {opt.aw_pred.toFixed(2)} [{opt.ci_lower.toFixed(2)}, {opt.ci_upper.toFixed(2)}]
                    </span>
                  </div>
                ))}
              </div>
            )}

            <div className="card">
              <button onClick={() => setIsPlaying((p) => !p)}>
                {isPlaying ? "Pause Playback" : "Play Playback"}
              </button>

              <div className="label">
                <span>Time Scrubber</span>
                <span>{curTime.toFixed(2)} s / 5.00 s</span>
              </div>
              <input
                type="range"
                min={0}
                max={Math.max(1, totalSamples - 1)}
                step={1}
                value={idx}
                onChange={handleScrub}
              />

              <div className="label">
                <span>Playback Speed</span>
                <span>{playbackSpeed.toFixed(2)}x</span>
              </div>
              <input
                type="range"
                min={0.25}
                max={2.0}
                step={0.25}
                value={playbackSpeed}
                onChange={(e) => setPlaybackSpeed(Number(e.target.value))}
              />

              <div className="label">
                <span>Visual Exaggeration</span>
                <span>{exaggeration}x</span>
              </div>
              <input
                type="range"
                min={1}
                max={50}
                step={1}
                value={exaggeration}
                onChange={(e) => setExaggeration(Number(e.target.value))}
              />
            </div>
          </>
        )}
      </aside>

      {activeTab === "validation" ? (
        <ValidationTab />
      ) : (
        <main className="canvas-col">
          <div className="canvas-stage">
            {!isSupported && (
              <div className="warning-banner">
                ⚠ Unsupported / OOD Operating Condition — Conformal uncertainty intervals widened.
              </div>
            )}
            <Canvas shadows camera={{ position: [2.6, 1.5, 3.2], fov: 45 }}>
              <QuarterCarScene
                playback={playback}
                timeIndexRef={timeIndexRef}
                isPlaying={isPlaying}
                playbackSpeed={playbackSpeed}
                exaggeration={exaggeration}
                speedKmh={querySpeed}
                onTimeTick={(val) => setCurrentIdx(val)}
              />
            </Canvas>
            <div className="hud-overlay">
              Drag to orbit • Scroll to zoom •{" "}
              {mode === "live"
                ? `Live TS (Class ${roadClass}, ${speedKmh} km/h, aw=${liveSim.aw.toFixed(2)} m/s²)`
                : selectedId}
            </div>
          </div>
          <SyncedCharts playback={playback} currentIdx={idx} />
        </main>
      )}
    </div>
  );
}
