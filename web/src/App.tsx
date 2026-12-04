import React, { useEffect, useMemo, useState } from "react";
import {
  fetchScenarios,
  postPredict,
  postRecommend,
  type PredictResponse,
  type RecommendResponse,
  type ScenarioMeta,
} from "./api/client";
import TopBar from "./components/layout/TopBar";
import LeftControlsPanel from "./components/layout/LeftControlsPanel";
import RideLabViewport from "./components/scene/RideLabViewport";
import RightAnalyticsPanel from "./components/layout/RightAnalyticsPanel";
import TimelineBar from "./components/layout/TimelineBar";
import { useRideLabStore } from "./store/useRideLabStore";

export default function App() {
  const { mode, scenarioId, setScenarioId, sliders, selectedDamping } = useRideLabStore();

  const [scenarios, setScenarios] = useState<ScenarioMeta[]>([]);
  const [loadingScenarios, setLoadingScenarios] = useState<boolean>(true);
  const [scenarioError, setScenarioError] = useState<string | null>(null);

  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [recommendation, setRecommendation] = useState<RecommendResponse | null>(null);
  const [loadingPredict, setLoadingPredict] = useState<boolean>(false);
  const [apiError, setApiError] = useState<string | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoadingScenarios(true);
    fetchScenarios(ctrl.signal)
      .then((data) => {
        setScenarios(data);
        if (data.length > 0 && !data.some((s) => s.scenario_id === scenarioId)) {
          setScenarioId(data[0].scenario_id);
        }
        setScenarioError(null);
      })
      .catch((err: unknown) => {
        if ((err as Error).name !== "AbortError") {
          setScenarioError(
            err instanceof Error ? err.message : "Failed to load scenarios from API."
          );
        }
      })
      .finally(() => setLoadingScenarios(false));
    return () => ctrl.abort();
  }, []);

  const activeScenario = useMemo(
    () => scenarios.find((s) => s.scenario_id === scenarioId),
    [scenarios, scenarioId]
  );

  const queryRoad =
    mode === "live" ? sliders.roadClass : activeScenario?.road_class ?? sliders.roadClass;
  const querySpeed =
    mode === "live" ? sliders.speedKmh : activeScenario?.speed_kmh ?? sliders.speedKmh;
  const queryMass =
    mode === "live"
      ? sliders.sprungMassKg
      : activeScenario?.sprung_mass_kg ?? sliders.sprungMassKg;
  const queryDamping =
    mode === "live"
      ? selectedDamping
      : activeScenario?.damping_setting ?? selectedDamping;

  useEffect(() => {
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => {
      setLoadingPredict(true);
      Promise.all([
        postPredict(
          {
            road_class: queryRoad,
            speed_kmh: querySpeed,
            sprung_mass_kg: queryMass,
            damping_setting: queryDamping,
          },
          ctrl.signal
        ),
        postRecommend(
          {
            road_class: queryRoad,
            speed_kmh: querySpeed,
            sprung_mass_kg: queryMass,
          },
          ctrl.signal
        ),
      ])
        .then(([pred, rec]) => {
          setPrediction(pred);
          setRecommendation(rec);
          setApiError(null);
        })
        .catch((err: unknown) => {
          if ((err as Error).name !== "AbortError") {
            setApiError(err instanceof Error ? err.message : "API request failed.");
          }
        })
        .finally(() => setLoadingPredict(false));
    }, 300);

    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [queryRoad, querySpeed, queryMass, queryDamping]);

  return (
    <div className="min-h-screen lg:h-screen w-full flex flex-col gap-2 p-2 lg:overflow-hidden">
      <TopBar
        scenarios={scenarios}
        loadingScenarios={loadingScenarios}
        scenarioError={scenarioError}
      />

      {/* Responsive middle workspace: 3D canvas first on mobile, 3-col on desktop */}
      <main className="flex-1 min-h-0 flex flex-col lg:flex-row gap-2">
        <div className="order-2 lg:order-1 flex">
          <LeftControlsPanel />
        </div>
        <div className="order-1 lg:order-2 flex-1 min-w-0 min-h-[380px] lg:h-full flex">
          <RideLabViewport activeScenario={activeScenario} awLive={prediction?.aw_pred} />
        </div>
        <div className="order-3 lg:order-3 flex">
          <RightAnalyticsPanel
            prediction={prediction}
            recommendation={recommendation}
            loadingPredict={loadingPredict}
            apiError={apiError}
          />
        </div>
      </main>

      <TimelineBar />
    </div>
  );
}
