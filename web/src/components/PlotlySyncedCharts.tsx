import React, { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";
import type { PlaybackSeries } from "./QuarterCarScene";

interface PlotlySyncedChartsProps {
  playback: PlaybackSeries | null;
  currentTimeS: number;
}

export default function PlotlySyncedCharts({ playback, currentTimeS }: PlotlySyncedChartsProps) {
  const divRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!divRef.current || !playback || !playback.time_s?.length) return;
    const t = playback.time_s;
    const traces: Plotly.Data[] = [];

    if (playback.raw_body_acc) {
      traces.push({
        x: t,
        y: playback.raw_body_acc,
        name: "Raw",
        type: "scatter",
        mode: "lines",
        line: { color: "rgba(248,113,113,0.65)", width: 1 },
      });
    }
    if (playback.fused_body_acc) {
      traces.push({
        x: t,
        y: playback.fused_body_acc,
        name: "Fused",
        type: "scatter",
        mode: "lines",
        line: { color: "#3b82f6", width: 2 },
      });
    }
    if (playback.twin_body_acc) {
      traces.push({
        x: t,
        y: playback.twin_body_acc,
        name: "Twin",
        type: "scatter",
        mode: "lines",
        line: { color: "#22c55e", width: 1.5, dash: "dash" },
      });
    }

    const layout: Partial<Plotly.Layout> = {
      title: { text: "Body Acceleration: Raw vs Fused vs Twin [m/s²]", font: { size: 12, color: "#cbd5e1" } },
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#0b1220",
      margin: { l: 42, r: 14, t: 32, b: 30 },
      height: 225,
      xaxis: { title: { text: "Time [s]", font: { size: 10 } }, color: "#94a3b8", gridcolor: "#1e293b" },
      yaxis: { color: "#94a3b8", gridcolor: "#1e293b" },
      legend: { orientation: "h", y: 1.15, x: 0, font: { size: 10, color: "#cbd5e1" } },
      shapes: [
        {
          type: "line",
          x0: currentTimeS,
          x1: currentTimeS,
          y0: 0,
          y1: 1,
          yref: "paper",
          line: { color: "#f8fafc", width: 1.5, dash: "dot" },
        },
      ],
    };

    Plotly.react(divRef.current, traces, layout, { displayModeBar: false, responsive: true });
  }, [playback]);

  useEffect(() => {
    if (!divRef.current || !playback?.time_s?.length) return;
    Plotly.relayout(divRef.current, {
      shapes: [
        {
          type: "line",
          x0: currentTimeS,
          x1: currentTimeS,
          y0: 0,
          y1: 1,
          yref: "paper",
          line: { color: "#f8fafc", width: 1.5, dash: "dot" },
        },
      ],
    });
  }, [currentTimeS, playback]);

  return <div ref={divRef} className="plotly-container" />;
}
