import React from "react";

export interface ShapContribution {
  feature: string;
  value: number;
}

interface ShapExplanationProps {
  shapTop?: ShapContribution[];
  baseValue?: number;
}

const FEATURE_LABELS: Record<string, string> = {
  aw_twin: "Twin Nominal aw",
  speed_kmh: "Speed (km/h)",
  sprung_mass_kg: "Sprung Mass (kg)",
  road_class: "Road Class",
  damping_setting: "Damping Preset",
  fused_body_acc_rms: "Fused Body Acc RMS",
  fused_susp_travel_rms: "Fused Susp Travel RMS",
  fused_road_rms: "Fused Road RMS",
  body_acc_rms_est: "Fused Body Acc RMS",
  susp_travel_rms_est: "Fused Susp Travel RMS",
  road_est_rms: "Fused Road RMS",
};

export default function ShapExplanation({ shapTop, baseValue }: ShapExplanationProps) {
  if (!shapTop || shapTop.length === 0) {
    return null;
  }

  const maxAbs = Math.max(...shapTop.map((item) => Math.abs(item.value)), 1e-4);

  return (
    <div className="card">
      <div className="label">
        <span>SHAP Residual Explanation</span>
        {typeof baseValue === "number" && <span>base {baseValue.toFixed(3)}</span>}
      </div>
      <div className="shap-list">
        {shapTop.map((item) => {
          const pct = Math.min(100, (Math.abs(item.value) / maxAbs) * 100);
          const pos = item.value >= 0;
          const label = FEATURE_LABELS[item.feature] ?? item.feature;
          return (
            <div key={item.feature} className="shap-row">
              <div className="shap-meta">
                <span className="shap-name" title={item.feature}>
                  {label}
                </span>
                <span className={`shap-val ${pos ? "pos" : "neg"}`}>
                  {pos ? "+" : ""}
                  {item.value.toFixed(4)}
                </span>
              </div>
              <div className="shap-track">
                <div
                  className={`shap-bar ${pos ? "pos" : "neg"}`}
                  style={{ width: `${Math.max(3, pct)}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
