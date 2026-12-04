import React from "react";
import { BarChart3, CheckCircle2, ShieldAlert, Sliders } from "lucide-react";
import type { PredictResponse, RecommendResponse } from "../../api/client";
import { useRideLabStore, type RightTab } from "../../store/useRideLabStore";

interface RightAnalyticsPanelProps {
  prediction: PredictResponse | null;
  recommendation: RecommendResponse | null;
  loadingPredict: boolean;
  apiError: string | null;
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
}: RightAnalyticsPanelProps) {
  const { rightTab, setRightTab, selectedDamping, setSelectedDamping } = useRideLabStore();

  return (
    <aside className="rl-panel p-4 flex flex-col gap-3 w-full lg:w-[390px] shrink-0 overflow-y-auto">
      {/* Tab Bar */}
      <div className="rl-surface p-1 grid grid-cols-3 gap-1" role="tablist">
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

      {apiError && (
        <div
          role="alert"
          className="rounded-lg border border-comfortRed/40 bg-comfortRed/10 px-3 py-2 text-xs text-comfortRed"
        >
          {apiError}
        </div>
      )}

      {rightTab === "overview" && (
        <>
          {/* Comfort Gauge Placeholder + API readout */}
          <div className="rl-surface p-3 flex flex-col gap-2">
            <div className="flex items-center justify-between text-xs">
              <span className="text-[var(--rl-muted)]">Comfort Prediction (90% CI)</span>
              {prediction ? (
                <span
                  className={`px-2 py-0.5 rounded-full text-[11px] font-semibold inline-flex items-center gap-1 ${
                    prediction.supported
                      ? "bg-comfortGreen/15 text-comfortGreen border border-comfortGreen/30"
                      : "bg-comfortRed/15 text-comfortRed border border-comfortRed/30"
                  }`}
                >
                  {prediction.supported ? (
                    <CheckCircle2 className="h-3 w-3" />
                  ) : (
                    <ShieldAlert className="h-3 w-3" />
                  )}
                  {prediction.supported ? "Supported" : "Unsupported"}
                </span>
              ) : (
                <span className="text-[11px] text-[var(--rl-muted)]">
                  {loadingPredict ? "Predicting…" : "—"}
                </span>
              )}
            </div>
            <div className="flex items-baseline justify-between">
              <span className="text-2xl font-mono font-bold text-cyanTwin">
                {prediction ? `${prediction.aw_pred.toFixed(3)} m/s²` : "—"}
              </span>
              <span className="text-xs font-medium text-[var(--rl-muted)]">
                {prediction ? prediction.comfort_class : "Awaiting /predict"}
              </span>
            </div>
            {prediction && (
              <div className="text-[11px] font-mono text-[var(--rl-muted)]">
                Interval [{prediction.ci_lower.toFixed(3)}, {prediction.ci_upper.toFixed(3)}]
              </div>
            )}
          </div>

          {/* uPlot Synced Charts Placeholder */}
          <div className="rl-surface p-3 flex flex-col gap-2 min-h-[180px] justify-center items-center text-center">
            <BarChart3 className="h-6 w-6 text-cyanTwin/70" />
            <div className="text-xs font-medium">Synced uPlot Time-Series</div>
            <div className="text-[11px] text-[var(--rl-muted)]">
              Body acc (raw vs fused vs twin), suspension travel & road +/-2σ band (Stage 6).
            </div>
          </div>
        </>
      )}

      {rightTab === "recommender" && (
        <div className="rl-surface p-3 flex flex-col gap-2">
          <div className="flex items-center justify-between text-xs">
            <span className="text-[var(--rl-muted)] flex items-center gap-1.5">
              <Sliders className="h-3.5 w-3.5 text-cyanTwin" />
              Damping Recommender
            </span>
            {recommendation && (
              <span className="font-mono text-[11px] text-cyanTwin">
                Best: {recommendation.recommended_damping}
              </span>
            )}
          </div>
          {recommendation ? (
            <div className="flex flex-col gap-2">
              {recommendation.options.map((opt) => {
                const isBest = opt.damping_setting === recommendation.recommended_damping;
                const isSelected = opt.damping_setting === selectedDamping;
                return (
                  <button
                    key={opt.damping_setting}
                    type="button"
                    onClick={() => setSelectedDamping(opt.damping_setting)}
                    className={`w-full text-left p-2.5 rounded-lg border text-xs transition flex items-center justify-between ${
                      isBest
                        ? "border-comfortGreen/50 bg-comfortGreen/10"
                        : isSelected
                          ? "border-cyanTwin/50 bg-cyanTwin/10"
                          : "border-[var(--rl-border)] hover:border-cyanTwin/30"
                    }`}
                  >
                    <span className="capitalize font-semibold">
                      {opt.damping_setting} {isBest && "★"}
                    </span>
                    <span className="font-mono text-[11px]">
                      {opt.aw_pred.toFixed(3)} [{opt.ci_lower.toFixed(2)},{" "}
                      {opt.ci_upper.toFixed(2)}]
                    </span>
                  </button>
                );
              })}
            </div>
          ) : (
            <div className="text-xs text-[var(--rl-muted)] py-4 text-center">
              Connect FastAPI to load /recommend options.
            </div>
          )}
        </div>
      )}

      {rightTab === "validation" && (
        <div className="rl-surface p-4 text-xs text-[var(--rl-muted)] text-center">
          Validation tables (CV vs stress, coverage, ablation, OOD list) will render here in
          Stage 6 from <span className="font-mono">/validation</span>.
        </div>
      )}
    </aside>
  );
}
