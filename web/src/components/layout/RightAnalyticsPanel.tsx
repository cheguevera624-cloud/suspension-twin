import React from "react";
import type {
  PlaybackResponse,
  PredictResponse,
  RecommendResponse,
  ScenarioMeta,
} from "../../api/client";
import type { LiveOrPlaybackData } from "../../sim/interpolation";
import { useRideLabStore, type RightTab } from "../../store/useRideLabStore";
import ComfortGaugePanel from "../viz/ComfortGaugePanel";
import RecommenderPanel from "../viz/RecommenderPanel";
import UPlotSyncedCharts from "../viz/UPlotSyncedCharts";
import ValidationPanel from "../viz/ValidationPanel";

interface RightAnalyticsPanelProps {
  prediction: PredictResponse | null;
  recommendation: RecommendResponse | null;
  loadingPredict: boolean;
  apiError: string | null;
  mode: "playback" | "live";
  recordedAw?: number;
  series: LiveOrPlaybackData | PlaybackResponse | null;
  scenarios: ScenarioMeta[];
  onRetry: () => void;
}

const TABS: Array<{ id: RightTab; label: string }> = [
  { id: "overview", label: "Comfort & Charts" },
  { id: "recommender", label: "Recommender" },
  { id: "validation", label: "Validation" },
];

export default function RightAnalyticsPanel({
  prediction,
  recommendation,
  loadingPredict,
  apiError,
  mode,
  recordedAw,
  series,
  scenarios,
  onRetry,
}: RightAnalyticsPanelProps) {
  const { rightTab, setRightTab } = useRideLabStore();

  return (
    <aside className="rl-panel p-4 flex flex-col gap-3 w-full lg:w-[400px] shrink-0 overflow-y-auto rounded-t-2xl lg:rounded-[12px] max-h-[65vh] lg:max-h-none">
      {/* Mobile bottom-sheet handle */}
      <div className="lg:hidden w-10 h-1 rounded-full bg-slate-500/40 mx-auto -mt-1 mb-0.5 shrink-0" />

      {/* Tab Bar */}
      <div className="rl-surface p-1 grid grid-cols-3 gap-1 shrink-0" role="tablist">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={rightTab === t.id}
            onClick={() => setRightTab(t.id)}
            className={`py-1.5 px-2 rounded-md text-xs font-medium transition ${
              rightTab === t.id
                ? "bg-cyanTwin text-slate-950 font-semibold"
                : "text-[var(--rl-muted)] hover:text-[var(--rl-text)]"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {rightTab === "overview" && (
        <>
          <ComfortGaugePanel
            prediction={prediction}
            loading={loadingPredict}
            mode={mode}
            recordedAw={recordedAw}
          />
          <UPlotSyncedCharts series={series} />
        </>
      )}

      {rightTab === "recommender" && (
        <RecommenderPanel
          recommendation={recommendation}
          loading={loadingPredict}
          error={apiError}
          onRetry={onRetry}
        />
      )}

      {rightTab === "validation" && <ValidationPanel scenarios={scenarios} />}
    </aside>
  );
}
