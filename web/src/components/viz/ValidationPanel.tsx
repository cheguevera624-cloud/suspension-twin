import React, { useEffect, useState } from "react";
import {
  fetchValidation,
  type ScenarioMeta,
  type ValidationResponse,
} from "../../api/client";

interface ValidationPanelProps {
  scenarios: ScenarioMeta[];
}

function fmt(v: string | number | null | undefined, digits = 4): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "number") return Number.isFinite(v) ? v.toFixed(digits) : "—";
  return String(v);
}

export default function ValidationPanel({ scenarios }: ValidationPanelProps) {
  const [data, setData] = useState<ValidationResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [retryCount, setRetryCount] = useState(0);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoading(true);
    fetchValidation(ctrl.signal)
      .then((res) => {
        setData(res);
        setError(null);
      })
      .catch((err: unknown) => {
        if ((err as Error).name !== "AbortError") {
          setError(err instanceof Error ? err.message : "Failed to load /validation");
        }
      })
      .finally(() => setLoading(false));
    return () => ctrl.abort();
  }, [retryCount]);

  if (loading && !data) {
    return (
      <div className="rl-surface p-4 text-xs text-[var(--rl-muted)] text-center">
        Loading validation metrics…
      </div>
    );
  }

  if (error && !data) {
    return (
      <div className="rl-surface p-4 flex flex-col items-center gap-2 text-center">
        <span className="text-xs text-comfortRed">{error}</span>
        <button
          type="button"
          onClick={() => setRetryCount((c) => c + 1)}
          className="px-3 py-1 rounded-md text-xs bg-cyanTwin text-slate-950 font-medium"
        >
          Retry
        </button>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="rl-surface p-4 text-xs text-[var(--rl-muted)] text-center">
        No validation data available.
      </div>
    );
  }

  const unsupportedScenarios = scenarios.filter((s) => !s.supported);

  return (
    <div className="flex flex-col gap-3 text-[11px]">
      <div className="rl-surface p-2.5 flex items-center justify-between">
        <span className="text-[var(--rl-muted)]">Recommender Accuracy</span>
        <span className="font-mono font-semibold text-comfortGreen">
          {(data.recommender_accuracy * 100).toFixed(1)}% ({data.recommender_count} scenarios)
        </span>
      </div>

      {/* 1. CV vs Stress Table */}
      <div className="rl-surface p-2.5 flex flex-col gap-1.5">
        <div className="text-xs font-semibold">1. CV vs Stress Split</div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse font-mono">
            <thead>
              <tr className="border-b border-[var(--rl-border)] text-[var(--rl-muted)]">
                <th className="py-1 pr-2">Split</th>
                <th className="py-1 pr-2">Model</th>
                <th className="py-1 pr-2">MAE</th>
                <th className="py-1 pr-2">RMSE</th>
                <th className="py-1">R²</th>
              </tr>
            </thead>
            <tbody>
              {data.metrics_summary.map((r, i) => (
                <tr key={i} className="border-b border-[var(--rl-border)]/50">
                  <td className="py-1 pr-2">{fmt(r.split)}</td>
                  <td className="py-1 pr-2">{fmt(r.model)}</td>
                  <td className="py-1 pr-2">{fmt(r.mae)}</td>
                  <td className="py-1 pr-2">{fmt(r.rmse)}</td>
                  <td className="py-1">{fmt(r.r2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 2. Conformal Coverage & OOD */}
      <div className="rl-surface p-2.5 flex flex-col gap-1.5">
        <div className="text-xs font-semibold">2. Conformal Coverage & OOD</div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse font-mono">
            <thead>
              <tr className="border-b border-[var(--rl-border)] text-[var(--rl-muted)]">
                <th className="py-1 pr-2">Split</th>
                <th className="py-1 pr-2">90% Cov</th>
                <th className="py-1 pr-2">Width</th>
                <th className="py-1 pr-2">OOD %</th>
                <th className="py-1">MAE Sup</th>
              </tr>
            </thead>
            <tbody>
              {data.phase6_summary.map((r, i) => (
                <tr key={i} className="border-b border-[var(--rl-border)]/50">
                  <td className="py-1 pr-2">{fmt(r.split)}</td>
                  <td className="py-1 pr-2">
                    {typeof r.coverage_90 === "number" ? `${(r.coverage_90 * 100).toFixed(1)}%` : "—"}
                  </td>
                  <td className="py-1 pr-2">{fmt(r.mean_width_90, 3)}</td>
                  <td className="py-1 pr-2">
                    {typeof r.unsupported_rate === "number"
                      ? `${(r.unsupported_rate * 100).toFixed(1)}%`
                      : "—"}
                  </td>
                  <td className="py-1">{fmt(r.mae_supported, 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 3. Ablation Study */}
      <div className="rl-surface p-2.5 flex flex-col gap-1.5">
        <div className="text-xs font-semibold">3. Ablation Study</div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse font-mono">
            <thead>
              <tr className="border-b border-[var(--rl-border)] text-[var(--rl-muted)]">
                <th className="py-1 pr-2">Variant</th>
                <th className="py-1 pr-2">CV MAE</th>
                <th className="py-1 pr-2">Stress MAE</th>
                <th className="py-1">Stress R²</th>
              </tr>
            </thead>
            <tbody>
              {data.ablation_summary.map((r, i) => (
                <tr key={i} className="border-b border-[var(--rl-border)]/50">
                  <td className="py-1 pr-2">{fmt(r.variant)}</td>
                  <td className="py-1 pr-2">{fmt(r.cv_mae)}</td>
                  <td className="py-1 pr-2">{fmt(r.stress_mae)}</td>
                  <td className="py-1">{fmt(r.stress_r2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 4. Unsupported OOD Conditions */}
      <div className="rl-surface p-2.5 flex flex-col gap-1.5">
        <div className="flex items-center justify-between">
          <span className="text-xs font-semibold">4. Unsupported Conditions</span>
          <span className="font-mono text-comfortRed">{unsupportedScenarios.length} flagged</span>
        </div>
        {unsupportedScenarios.length === 0 ? (
          <div className="text-[var(--rl-muted)]">All scenarios inside OOD support region.</div>
        ) : (
          <ul className="max-h-32 overflow-y-auto flex flex-col gap-1 font-mono">
            {unsupportedScenarios.slice(0, 25).map((s) => (
              <li
                key={s.scenario_id}
                className="flex justify-between px-2 py-1 rounded bg-comfortRed/10 text-comfortRed"
              >
                <span>
                  {s.scenario_id} · Cl {s.road_class}
                </span>
                <span>
                  {Math.round(s.speed_kmh)} km/h · {Math.round(s.sprung_mass_kg)} kg ·{" "}
                  {s.damping_setting}
                </span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
