import React, { useMemo } from "react";
import { Pause, Play } from "lucide-react";
import { useRideLabStore } from "../../store/useRideLabStore";

const SPEED_OPTIONS = [0.25, 0.5, 1, 2, 4];

interface TimelineBarProps {
  dropoutMask?: boolean[];
  anomalyMask?: boolean[];
}

function buildMaskSpans(mask?: boolean[]): Array<{ leftPct: number; widthPct: number }> {
  if (!mask || mask.length === 0) return [];
  const n = mask.length;
  const spans: Array<{ leftPct: number; widthPct: number }> = [];
  let start: number | null = null;
  for (let i = 0; i <= n; i += 1) {
    const active = i < n ? mask[i] : false;
    if (active && start === null) {
      start = i;
    } else if (!active && start !== null) {
      spans.push({
        leftPct: (start / n) * 100,
        widthPct: Math.max(0.5, ((i - start) / n) * 100),
      });
      start = null;
    }
  }
  return spans;
}

export default function TimelineBar({ dropoutMask, anomalyMask }: TimelineBarProps) {
  const {
    playing,
    togglePlaying,
    playbackTime,
    playbackDuration,
    setPlaybackTime,
    speed,
    setSpeed,
  } = useRideLabStore();

  const dropoutSpans = useMemo(() => buildMaskSpans(dropoutMask), [dropoutMask]);
  const anomalySpans = useMemo(() => buildMaskSpans(anomalyMask), [anomalyMask]);

  return (
    <footer className="rl-panel px-4 py-2.5 flex flex-wrap items-center gap-3 z-20">
      <button
        type="button"
        onClick={togglePlaying}
        aria-label={playing ? "Pause playback" : "Play playback"}
        className="h-8 w-8 rounded-lg bg-cyanTwin text-slate-950 flex items-center justify-center hover:opacity-90 transition shrink-0"
      >
        {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
      </button>

      <div className="flex items-center gap-2 text-xs font-mono text-[var(--rl-muted)] shrink-0">
        <span>{playbackTime.toFixed(2)}s</span>
        <span>/</span>
        <span>{playbackDuration.toFixed(2)}s</span>
      </div>

      {/* Scrubber with shaded dropout (amber) & anomaly (red) regions */}
      <div className="relative flex-1 min-w-[180px] flex items-center h-6">
        <div className="absolute inset-x-0 h-2 rounded-full bg-slate-500/20 overflow-hidden pointer-events-none">
          {dropoutSpans.map((sp, i) => (
            <div
              key={`d-${i}`}
              className="absolute top-0 bottom-0 bg-amberSensor/60"
              style={{ left: `${sp.leftPct}%`, width: `${sp.widthPct}%` }}
              title="Sensor dropout"
            />
          ))}
          {anomalySpans.map((sp, i) => (
            <div
              key={`a-${i}`}
              className="absolute top-0 bottom-0 bg-comfortRed/80"
              style={{ left: `${sp.leftPct}%`, width: `${sp.widthPct}%` }}
              title="Sensor anomaly"
            />
          ))}
        </div>
        <input
          type="range"
          aria-label="Timeline scrubber"
          min={0}
          max={playbackDuration}
          step={0.01}
          value={playbackTime}
          onChange={(e) => setPlaybackTime(Number(e.target.value))}
          className="relative w-full accent-cyanTwin bg-transparent cursor-pointer"
        />
      </div>

      {/* Playback Speed */}
      <div
        className="rl-surface p-0.5 flex items-center gap-0.5"
        role="group"
        aria-label="Playback speed"
      >
        {SPEED_OPTIONS.map((sp) => (
          <button
            key={sp}
            type="button"
            onClick={() => setSpeed(sp)}
            className={`px-2 py-1 rounded-md text-[11px] font-mono transition ${
              speed === sp
                ? "bg-cyanTwin text-slate-950 font-semibold"
                : "text-[var(--rl-muted)] hover:text-[var(--rl-text)]"
            }`}
          >
            {sp}x
          </button>
        ))}
      </div>
    </footer>
  );
}
