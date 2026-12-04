import React from "react";
import { Pause, Play } from "lucide-react";
import { useRideLabStore } from "../../store/useRideLabStore";

const SPEED_OPTIONS = [0.25, 0.5, 1, 2, 4];

export default function TimelineBar() {
  const {
    playing,
    togglePlaying,
    playbackTime,
    playbackDuration,
    setPlaybackTime,
    speed,
    setSpeed,
  } = useRideLabStore();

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

      {/* Scrubber with placeholder dropout/anomaly track */}
      <div className="relative flex-1 min-w-[180px] flex items-center">
        <input
          type="range"
          aria-label="Timeline scrubber"
          min={0}
          max={playbackDuration}
          step={0.01}
          value={playbackTime}
          onChange={(e) => setPlaybackTime(Number(e.target.value))}
          className="w-full accent-cyanTwin"
        />
      </div>

      {/* Playback Speed */}
      <div className="rl-surface p-0.5 flex items-center gap-0.5" role="group" aria-label="Playback speed">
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
