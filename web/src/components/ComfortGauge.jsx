import React from "react";

const ZONES = [
  { max: 0.315, color: "#16a34a", label: "Not uncomf." },
  { max: 0.63, color: "#84cc16", label: "A little" },
  { max: 1.0, color: "#eab308", label: "Fairly" },
  { max: 1.6, color: "#f97316", label: "Uncomf." },
  { max: 2.5, color: "#ef4444", label: "Very" },
  { max: 4.0, color: "#991b1b", label: "Extreme" },
];

export default function ComfortGauge({ prediction }) {
  if (!prediction) return null;
  const maxScale = 4.0;
  const clampPct = (v) => Math.max(0, Math.min(100, (v / maxScale) * 100));

  const predPct = clampPct(prediction.aw_pred);
  const loPct = clampPct(prediction.ci_lower);
  const hiPct = clampPct(prediction.ci_upper);

  return (
    <div className="card">
      <div className="label">
        <span>Comfort Gauge (90% Conformal CI)</span>
        <span className={`badge ${prediction.supported ? "supported" : "unsupported"}`}>
          {prediction.supported ? "Supported" : "Unsupported"}
        </span>
      </div>

      <div className="gauge-bar">
        {ZONES.map((z, i) => {
          const prev = i === 0 ? 0 : ZONES[i - 1].max;
          const w = ((z.max - prev) / maxScale) * 100;
          return <div key={z.label} style={{ width: `${w}%`, background: z.color }} />;
        })}
        <div
          className="gauge-ci"
          style={{ left: `${loPct}%`, width: `${Math.max(1, hiPct - loPct)}%` }}
        />
        <div className="gauge-marker" style={{ left: `${predPct}%` }} />
      </div>

      <div className="label">
        <span>
          <strong>{prediction.aw_pred.toFixed(3)} m/s²</strong> [{prediction.ci_lower.toFixed(2)},{" "}
          {prediction.ci_upper.toFixed(2)}]
        </span>
        <span>{prediction.comfort_class}</span>
      </div>
    </div>
  );
}
