import React from "react";

function buildPath(values, width, height, yMin, yMax) {
  if (!values || values.length === 0) return "";
  const n = values.length;
  const span = Math.max(yMax - yMin, 1e-6);
  let d = "";
  let penDown = false;
  for (let i = 0; i < n; i++) {
    const v = values[i];
    if (v === null || v === undefined || !Number.isFinite(v)) {
      penDown = false;
      continue;
    }
    const x = (i / Math.max(n - 1, 1)) * width;
    const y = height - ((v - yMin) / span) * height;
    d += `${penDown ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)} `;
    penDown = true;
  }
  return d;
}

function SignalPlot({ title, series, cursorIdx, nSamples, unit }) {
  const width = 520;
  const height = 108;

  const allVals = series
    .flatMap((s) => s.data || [])
    .filter((v) => v !== null && v !== undefined && Number.isFinite(v));
  const maxAbs = allVals.length > 0 ? Math.max(...allVals.map((v) => Math.abs(v)), 0.1) : 1.0;
  const yMin = -maxAbs * 1.1;
  const yMax = maxAbs * 1.1;
  const cursorX = (cursorIdx / Math.max(nSamples - 1, 1)) * width;

  return (
    <div className="chart-box">
      <div className="chart-header">
        <span>{title} ({unit})</span>
        <div className="chart-legend">
          {series.map((s) => (
            <span key={s.label} style={{ color: s.color }}>
              ● {s.label}
            </span>
          ))}
        </div>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" preserveAspectRatio="none">
        <line x1={0} y1={height / 2} x2={width} y2={height / 2} stroke="#1e293b" strokeWidth="1" />
        {series.map((s) => (
          <path
            key={s.label}
            d={buildPath(s.data, width, height, yMin, yMax)}
            fill="none"
            stroke={s.color}
            strokeWidth={s.width || 1.5}
            strokeDasharray={s.dash || undefined}
            opacity={s.opacity ?? 0.9}
          />
        ))}
        <line
          x1={cursorX}
          y1={0}
          x2={cursorX}
          y2={height}
          stroke="#f8fafc"
          strokeWidth="1.5"
          strokeDasharray="3,3"
        />
      </svg>
    </div>
  );
}

export default function SyncedCharts({ playback, currentIdx }) {
  if (!playback || !playback.time_s?.length) {
    return null;
  }
  const nSamples = playback.time_s.length;

  const bodySeries = [];
  if (playback.raw_body_acc) {
    bodySeries.push({ label: "Raw", data: playback.raw_body_acc, color: "#f87171", width: 1.0, opacity: 0.55 });
  }
  if (playback.fused_body_acc) {
    bodySeries.push({ label: "Fused", data: playback.fused_body_acc, color: "#3b82f6", width: 1.7 });
  }
  if (playback.twin_body_acc) {
    bodySeries.push({ label: "Twin", data: playback.twin_body_acc, color: "#22c55e", width: 1.4, dash: "4,3" });
  }

  const suspSeries = [];
  if (playback.raw_suspension_travel) {
    suspSeries.push({
      label: "Raw",
      data: playback.raw_suspension_travel.map((v) => (v == null ? null : v * 1000)),
      color: "#f87171",
      width: 1.0,
      opacity: 0.55,
    });
  }
  if (playback.fused_suspension_travel) {
    suspSeries.push({
      label: "Fused",
      data: playback.fused_suspension_travel.map((v) => (v == null ? null : v * 1000)),
      color: "#a855f7",
      width: 1.6,
    });
  }
  if (playback.fused_road_elevation) {
    suspSeries.push({
      label: "Road",
      data: playback.fused_road_elevation.map((v) => (v == null ? null : v * 1000)),
      color: "#f59e0b",
      width: 1.2,
    });
  }

  return (
    <div className="charts-strip">
      <SignalPlot
        title="Body Acceleration"
        unit="m/s²"
        series={bodySeries}
        cursorIdx={currentIdx}
        nSamples={nSamples}
      />
      <SignalPlot
        title="Suspension Travel & Road"
        unit="mm"
        series={suspSeries}
        cursorIdx={currentIdx}
        nSamples={nSamples}
      />
    </div>
  );
}
