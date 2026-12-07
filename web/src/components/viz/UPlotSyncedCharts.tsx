import React, { useEffect, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import type { PlaybackResponse } from "../../api/client";
import type { LiveOrPlaybackData } from "../../sim/interpolation";
import { useRideLabStore } from "../../store/useRideLabStore";

interface UPlotSyncedChartsProps {
  series: LiveOrPlaybackData | PlaybackResponse | null;
}

interface MaskSpan {
  t0: number;
  t1: number;
}

function extractMaskSpans(timeS: number[], mask?: boolean[]): MaskSpan[] {
  if (!mask || mask.length === 0 || timeS.length === 0) return [];
  const spans: MaskSpan[] = [];
  const n = Math.min(timeS.length, mask.length);
  let start: number | null = null;
  for (let i = 0; i <= n; i += 1) {
    const active = i < n ? mask[i] : false;
    if (active && start === null) {
      start = i;
    } else if (!active && start !== null) {
      spans.push({ t0: timeS[start], t1: timeS[Math.min(n - 1, i)] });
      start = null;
    }
  }
  return spans;
}

interface ChartCardProps {
  title: string;
  timeS: number[];
  data: uPlot.AlignedData;
  seriesCfg: uPlot.Series[];
  dropoutSpans: MaskSpan[];
  anomalySpans: MaskSpan[];
  bandUpperIdx?: number;
  bandLowerIdx?: number;
}

function UPlotCard({
  title,
  timeS,
  data,
  seriesCfg,
  dropoutSpans,
  anomalySpans,
  bandUpperIdx,
  bandLowerIdx,
}: ChartCardProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const plotRef = useRef<uPlot | null>(null);
  const timeRef = useRef<number>(useRideLabStore.getState().playbackTime);

  useEffect(() => {
    const unsub = useRideLabStore.subscribe((state) => {
      timeRef.current = state.playbackTime;
      plotRef.current?.redraw(false);
    });
    return unsub;
  }, []);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || timeS.length === 0) return;

    const width = Math.max(240, el.clientWidth - 8);
    const opts: uPlot.Options = {
      width,
      height: 128,
      padding: [8, 8, 2, 2],
      legend: { show: true },
      cursor: { show: false },
      scales: { x: { time: false } },
      axes: [
        {
          stroke: "#94a3b8",
          grid: { stroke: "rgba(148,163,184,0.12)" },
          font: "10px JetBrains Mono, monospace",
          size: 22,
        },
        {
          stroke: "#94a3b8",
          grid: { stroke: "rgba(148,163,184,0.12)" },
          font: "10px JetBrains Mono, monospace",
          size: 40,
        },
      ],
      series: seriesCfg,
      hooks: {
        draw: [
          (u) => {
            const ctx = u.ctx;
            const { top, height } = u.bbox;
            ctx.save();

            // Dropout regions (amber)
            ctx.fillStyle = "rgba(245, 158, 11, 0.16)";
            for (const sp of dropoutSpans) {
              const x0 = u.valToPos(sp.t0, "x", true);
              const x1 = u.valToPos(sp.t1, "x", true);
              ctx.fillRect(x0, top, Math.max(2, x1 - x0), height);
            }

            // Anomaly markers (red)
            ctx.fillStyle = "rgba(239, 68, 68, 0.24)";
            for (const sp of anomalySpans) {
              const x0 = u.valToPos(sp.t0, "x", true);
              const x1 = u.valToPos(sp.t1, "x", true);
              ctx.fillRect(x0, top, Math.max(2, x1 - x0), height);
            }

            // +/-2 sigma shaded band if present
            if (bandUpperIdx !== undefined && bandLowerIdx !== undefined) {
              const upper = u.data[bandUpperIdx];
              const lower = u.data[bandLowerIdx];
              const xs = u.data[0];
              if (upper && lower && xs.length > 1) {
                ctx.beginPath();
                for (let i = 0; i < xs.length; i += 1) {
                  const px = u.valToPos(xs[i], "x", true);
                  const py = u.valToPos(upper[i] as number, "y", true);
                  if (i === 0) ctx.moveTo(px, py);
                  else ctx.lineTo(px, py);
                }
                for (let i = xs.length - 1; i >= 0; i -= 1) {
                  const px = u.valToPos(xs[i], "x", true);
                  const py = u.valToPos(lower[i] as number, "y", true);
                  ctx.lineTo(px, py);
                }
                ctx.closePath();
                ctx.fillStyle = "rgba(34, 211, 238, 0.14)";
                ctx.fill();
              }
            }

            // Synced vertical time cursor
            const cx = u.valToPos(timeRef.current, "x", true);
            ctx.strokeStyle = "#22d3ee";
            ctx.lineWidth = 1.5;
            ctx.setLineDash([4, 3]);
            ctx.beginPath();
            ctx.moveTo(cx, top);
            ctx.lineTo(cx, top + height);
            ctx.stroke();

            ctx.restore();
          },
        ],
      },
    };

    const instance = new uPlot(opts, data, el);
    plotRef.current = instance;

    const ro = new ResizeObserver(() => {
      if (el && plotRef.current) {
        plotRef.current.setSize({ width: Math.max(240, el.clientWidth - 8), height: 128 });
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      instance.destroy();
      plotRef.current = null;
    };
  }, [timeS, data, seriesCfg, dropoutSpans, anomalySpans, bandUpperIdx, bandLowerIdx]);

  return (
    <div className="rl-surface p-2 flex flex-col gap-1">
      <div className="text-[11px] font-medium text-[var(--rl-muted)] px-1">{title}</div>
      <div ref={containerRef} className="w-full overflow-hidden" />
    </div>
  );
}

export default function UPlotSyncedCharts({ series }: UPlotSyncedChartsProps) {
  if (!series || !series.time_s?.length) {
    return (
      <div className="rl-surface p-4 text-xs text-[var(--rl-muted)] text-center">
        Awaiting time-series data for uPlot charts…
      </div>
    );
  }

  const timeS = series.time_s;
  const fullSeries = series as PlaybackResponse;
  const dropoutSpans = extractMaskSpans(timeS, fullSeries.dropout_mask);
  const anomalySpans = extractMaskSpans(timeS, fullSeries.anomaly_mask);

  // 1. Body Acceleration
  const accData: uPlot.AlignedData = [
    timeS,
    (series.raw_body_acc ?? timeS.map(() => null)) as Array<number | null>,
    (series.fused_body_acc ?? timeS.map(() => 0)) as number[],
    (fullSeries.twin_body_acc ?? timeS.map(() => null)) as Array<number | null>,
  ];
  const accSeries: uPlot.Series[] = [
    { label: "t [s]" },
    { label: "Raw", stroke: "rgba(245,158,11,0.75)", width: 1 },
    { label: "Fused", stroke: "#22d3ee", width: 2 },
    { label: "Twin", stroke: "#22c55e", width: 1.4, dash: [5, 3] },
  ];

  // 2. Suspension Travel (mm)
  const suspData: uPlot.AlignedData = [
    timeS,
    (series.raw_suspension_travel ?? timeS.map(() => null)).map((v) =>
      v === null ? null : v * 1000
    ),
    (series.fused_suspension_travel ?? timeS.map(() => 0)).map((v) => v * 1000),
  ];
  const suspSeries: uPlot.Series[] = [
    { label: "t [s]" },
    { label: "Raw", stroke: "rgba(245,158,11,0.75)", width: 1 },
    { label: "Fused", stroke: "#22d3ee", width: 2 },
  ];

  // 3. Road Estimate +/- 2 sigma (mm) — only show +/-2 sigma band when real Kalman fused_road_std is present
  const hasSigma = Boolean(series.fused_road_std?.length);
  const roadMm = (series.fused_road_elevation ?? timeS.map(() => 0)).map((v) => v * 1000);
  const stdMm = hasSigma
    ? (series.fused_road_std as number[]).map((v) => v * 2000)
    : timeS.map(() => 0);
  const roadUpper = roadMm.map((v, i) => v + stdMm[i]);
  const roadLower = roadMm.map((v, i) => v - stdMm[i]);
  const roadData: uPlot.AlignedData = hasSigma ? [timeS, roadMm, roadUpper, roadLower] : [timeS, roadMm];
  const roadSeries: uPlot.Series[] = hasSigma
    ? [
        { label: "t [s]" },
        { label: "Road", stroke: "#22d3ee", width: 1.8 },
        { label: "+2σ", stroke: "rgba(34,211,238,0.25)", width: 1 },
        { label: "-2σ", stroke: "rgba(34,211,238,0.25)", width: 1 },
      ]
    : [
        { label: "t [s]" },
        { label: "Road (Live Sim)", stroke: "#22d3ee", width: 1.8 },
      ];

  return (
    <div className="flex flex-col gap-2">
      <UPlotCard
        title="Body Acceleration: Raw vs Fused vs Twin [m/s²]"
        timeS={timeS}
        data={accData}
        seriesCfg={accSeries}
        dropoutSpans={dropoutSpans}
        anomalySpans={anomalySpans}
      />
      <UPlotCard
        title="Suspension Travel: Raw vs Fused [mm]"
        timeS={timeS}
        data={suspData}
        seriesCfg={suspSeries}
        dropoutSpans={dropoutSpans}
        anomalySpans={anomalySpans}
      />
      <UPlotCard
        title={hasSigma ? "Road Estimate ± 2σ [mm]" : "Road Profile [mm] (Live Sim)"}
        timeS={timeS}
        data={roadData}
        seriesCfg={roadSeries}
        dropoutSpans={dropoutSpans}
        anomalySpans={anomalySpans}
        bandUpperIdx={hasSigma ? 2 : undefined}
        bandLowerIdx={hasSigma ? 3 : undefined}
      />
    </div>
  );
}
