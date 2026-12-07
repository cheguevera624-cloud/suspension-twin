import React, { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import gsap from "gsap";
import { AlertTriangle, RefreshCw, WifiOff } from "lucide-react";
import {
  fetchPlayback,
  fetchScenarios,
  postPredict,
  postRecommend,
  type PlaybackResponse,
  type PredictResponse,
  type RecommendResponse,
  type ScenarioMeta,
} from "./api/client";
import TopBar from "./components/layout/TopBar";
import LeftControlsPanel from "./components/layout/LeftControlsPanel";
import RightAnalyticsPanel from "./components/layout/RightAnalyticsPanel";
import TimelineBar from "./components/layout/TimelineBar";
import { usePrefersReducedMotion } from "./hooks/usePrefersReducedMotion";
import type { LiveOrPlaybackData } from "./sim/interpolation";
import { useRideLabStore } from "./store/useRideLabStore";

const RideLabViewport = lazy(() => import("./components/scene/RideLabViewport"));

export default function App() {
  const {
    mode,
    scenarioId,
    setScenarioId,
    setPlaybackDuration,
    sliders,
    selectedDamping,
    roadEvent,
    eventNonce,
  } = useRideLabStore();

  const [scenarios, setScenarios] = useState<ScenarioMeta[]>([]);
  const [loadingScenarios, setLoadingScenarios] = useState<boolean>(true);
  const [scenarioError, setScenarioError] = useState<string | null>(null);

  const [playbackData, setPlaybackData] = useState<PlaybackResponse | null>(null);
  const [liveSimData, setLiveSimData] = useState<{
    playback: LiveOrPlaybackData | null;
    aw: number;
    isoClass: string;
  }>({ playback: null, aw: 0.42, isoClass: "—" });

  const workerRef = useRef<Worker | null>(null);
  const workerReqIdRef = useRef<number>(0);

  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [recommendation, setRecommendation] = useState<RecommendResponse | null>(null);
  const [loadingPredict, setLoadingPredict] = useState<boolean>(false);
  const [apiError, setApiError] = useState<string | null>(null);
  const [retryNonce, setRetryNonce] = useState<number>(0);

  const reducedMotion = usePrefersReducedMotion();
  const [introActive, setIntroActive] = useState<boolean>(() => !reducedMotion);
  const leftWrapRef = useRef<HTMLDivElement | null>(null);
  const rightWrapRef = useRef<HTMLDivElement | null>(null);

  const skipIntro = useCallback(() => {
    setIntroActive(false);
  }, []);

  useEffect(() => {
    if (!introActive || reducedMotion) return;
    const onSkip = () => setIntroActive(false);
    window.addEventListener("pointerdown", onSkip, { once: true });
    window.addEventListener("keydown", onSkip, { once: true });

    const ctx = gsap.context(() => {
      if (leftWrapRef.current) {
        gsap.from(leftWrapRef.current, { x: -24, opacity: 0, duration: 0.7, ease: "power2.out" });
      }
      if (rightWrapRef.current) {
        gsap.from(rightWrapRef.current, {
          x: 24,
          opacity: 0,
          duration: 0.7,
          delay: 0.12,
          ease: "power2.out",
        });
      }
    });

    return () => {
      window.removeEventListener("pointerdown", onSkip);
      window.removeEventListener("keydown", onSkip);
      ctx.revert();
    };
  }, [introActive, reducedMotion]);

  const handleRetry = useCallback(() => {
    setRetryNonce((n) => n + 1);
  }, []);

  // Load scenario list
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
  }, [retryNonce]);

  // Fetch /playback/{scenarioId} in Playback mode
  useEffect(() => {
    if (mode !== "playback" || !scenarioId) return;
    const ctrl = new AbortController();
    fetchPlayback(scenarioId, ctrl.signal)
      .then((pb) => {
        setPlaybackData(pb);
        if (pb.time_s?.length) {
          setPlaybackDuration(pb.time_s[pb.time_s.length - 1]);
        }
      })
      .catch((err: unknown) => {
        if ((err as Error).name !== "AbortError") {
          setApiError(err instanceof Error ? err.message : "Failed to load playback.");
        }
      });
    return () => ctrl.abort();
  }, [mode, scenarioId, setPlaybackDuration, retryNonce]);

  // Spawn 1 kHz Web Worker for Live mode
  useEffect(() => {
    const worker = new Worker(new URL("./sim/simWorker.ts", import.meta.url), {
      type: "module",
    });
    worker.onmessage = (e: MessageEvent) => {
      const { requestId, aw, isoClass, playback } = e.data;
      if (requestId === workerReqIdRef.current) {
        setLiveSimData({ playback, aw, isoClass });
        if (playback?.time_s?.length) {
          setPlaybackDuration(playback.time_s[playback.time_s.length - 1]);
        }
      }
    };
    workerRef.current = worker;
    return () => worker.terminate();
  }, [setPlaybackDuration]);

  useEffect(() => {
    if (!workerRef.current) return;
    workerReqIdRef.current += 1;
    workerRef.current.postMessage({
      requestId: workerReqIdRef.current,
      roadClass: sliders.roadClass,
      speedKmh: sliders.speedKmh,
      sprungMassKg: sliders.sprungMassKg,
      dampingSetting: selectedDamping,
      eventType: roadEvent,
      modelType: "half",
      nonlinear: true,
      skyhook: false,
    });
  }, [
    sliders.roadClass,
    sliders.speedKmh,
    sliders.sprungMassKg,
    selectedDamping,
    roadEvent,
    eventNonce,
  ]);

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
            setApiError(err instanceof Error ? err.message : "Backend API unreachable.");
          }
        })
        .finally(() => setLoadingPredict(false));
    }, 300);

    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [queryRoad, querySpeed, queryMass, queryDamping, retryNonce]);

  const activeSeries = mode === "live" ? liveSimData.playback : playbackData;
  const awLive =
    mode === "live"
      ? liveSimData.aw
      : prediction?.aw_pred ?? activeScenario?.aw_true ?? 0.42;
  const supportedFlag = prediction ? prediction.supported : activeScenario?.supported ?? true;
  const backendOffline = Boolean(scenarioError || apiError);

  return (
    <div className="min-h-screen lg:h-screen w-full flex flex-col gap-2 p-2 lg:overflow-hidden">
      <TopBar
        scenarios={scenarios}
        loadingScenarios={loadingScenarios}
        scenarioError={scenarioError}
      />

      {/* Slide-down Backend Offline Banner */}
      <AnimatePresence>
        {backendOffline && (
          <motion.div
            initial={{ opacity: 0, y: -12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -12 }}
            className="rl-panel border-amberSensor/40 bg-amberSensor/10 px-4 py-2 flex items-center justify-between gap-3 text-xs z-10"
            role="status"
          >
            <span className="flex items-center gap-2 text-amberSensor font-medium">
              <WifiOff className="h-4 w-4 shrink-0" />
              Backend offline ({scenarioError || apiError}). Live browser 3D sim still runs.
            </span>
            <button
              type="button"
              onClick={handleRetry}
              className="px-2.5 py-1 rounded-md bg-amberSensor text-slate-950 font-semibold inline-flex items-center gap-1 hover:opacity-90 transition shrink-0"
            >
              <RefreshCw className="h-3 w-3" />
              Retry
            </button>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Slide-down OOD Unsupported Warning Banner */}
      <AnimatePresence>
        {prediction && !prediction.supported && (
          <motion.div
            initial={{ opacity: 0, y: -14 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -14 }}
            className="rl-panel border-comfortRed/50 bg-comfortRed/15 px-4 py-2 flex items-center justify-between gap-3 text-xs text-comfortRed z-10"
            role="alert"
          >
            <span className="flex items-center gap-2 font-medium">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              Unsupported operating condition (OOD Mahalanobis distance d² ={" "}
              {prediction.maha_dist.toFixed(1)}). Conformal prediction is outside training support.
            </span>
          </motion.div>
        )}
      </AnimatePresence>

      <main className="flex-1 min-h-0 flex flex-col lg:flex-row gap-2">
        <div ref={leftWrapRef} className="order-2 lg:order-1 flex">
          <LeftControlsPanel />
        </div>
        <div className="order-1 lg:order-2 flex-1 min-w-0 min-h-[360px] lg:h-full flex">
          <Suspense
            fallback={
              <div className="rl-panel flex-1 flex items-center justify-center text-xs font-mono text-cyanTwin">
                Initializing 3D Ride Lab…
              </div>
            }
          >
            <RideLabViewport
              activeScenario={activeScenario}
              series={activeSeries}
              awLive={awLive}
              supported={supportedFlag}
              introActive={introActive}
              onIntroComplete={skipIntro}
            />
          </Suspense>
        </div>
        <div ref={rightWrapRef} className="order-3 lg:order-3 flex">
          <RightAnalyticsPanel
            prediction={prediction}
            recommendation={recommendation}
            loadingPredict={loadingPredict}
            apiError={apiError}
            mode={mode}
            recordedAw={activeScenario?.aw_true}
            series={activeSeries}
            scenarios={scenarios}
            onRetry={handleRetry}
          />
        </div>
      </main>

      <TimelineBar
        dropoutMask={mode === "playback" ? playbackData?.dropout_mask : undefined}
        anomalyMask={mode === "playback" ? playbackData?.anomaly_mask : undefined}
      />
    </div>
  );
}
