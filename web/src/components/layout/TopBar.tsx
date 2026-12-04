import React, { useMemo, useState } from "react";
import { Activity, Gauge, Moon, Search, Sparkles, Sun } from "lucide-react";
import type { ScenarioMeta } from "../../api/client";
import { useRideLabStore } from "../../store/useRideLabStore";

interface TopBarProps {
  scenarios: ScenarioMeta[];
  loadingScenarios: boolean;
  scenarioError: string | null;
}

export default function TopBar({
  scenarios,
  loadingScenarios,
  scenarioError,
}: TopBarProps) {
  const {
    mode,
    setMode,
    scenarioId,
    setScenarioId,
    theme,
    toggleTheme,
    quality,
    toggleQuality,
    showFps,
    setShowFps,
  } = useRideLabStore();

  const [query, setQuery] = useState("");
  const [dropdownOpen, setDropdownOpen] = useState(false);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return scenarios.slice(0, 60);
    return scenarios
      .filter(
        (s) =>
          s.scenario_id.toLowerCase().includes(q) ||
          `class ${s.road_class}`.toLowerCase().includes(q) ||
          s.damping_setting.toLowerCase().includes(q)
      )
      .slice(0, 60);
  }, [scenarios, query]);

  const activeScenario = useMemo(
    () => scenarios.find((s) => s.scenario_id === scenarioId),
    [scenarios, scenarioId]
  );

  return (
    <header className="rl-panel px-4 py-2 flex flex-wrap items-center justify-between gap-3 z-20">
      {/* Brand */}
      <div className="flex items-center gap-2.5">
        <div className="h-8 w-8 rounded-lg bg-cyanTwin/15 border border-cyanTwin/40 flex items-center justify-center text-cyanTwin">
          <Activity className="h-4 w-4" />
        </div>
        <div>
          <div className="text-sm font-bold tracking-tight leading-none">Ride Lab</div>
          <div className="text-[11px] text-[var(--rl-muted)] mt-0.5">
            Suspension Digital Twin
          </div>
        </div>
      </div>

      {/* Searchable Scenario Picker */}
      <div className="relative flex-1 min-w-[220px] max-w-md">
        <div className="rl-surface flex items-center gap-2 px-2.5 py-1.5">
          <Search className="h-3.5 w-3.5 text-[var(--rl-muted)] shrink-0" />
          <input
            type="text"
            aria-label="Search scenarios"
            value={dropdownOpen ? query : activeScenario ? `${activeScenario.scenario_id} · Class ${activeScenario.road_class} · ${Math.round(activeScenario.speed_kmh)} km/h · ${activeScenario.damping_setting}` : scenarioId}
            onFocus={() => {
              setQuery("");
              setDropdownOpen(true);
            }}
            onBlur={() => setTimeout(() => setDropdownOpen(false), 160)}
            onChange={(e) => {
              setQuery(e.target.value);
              setDropdownOpen(true);
            }}
            placeholder={loadingScenarios ? "Loading scenarios..." : "Search scenario, road class, damping..."}
            className="w-full bg-transparent text-xs outline-none font-mono"
          />
          {loadingScenarios && (
            <span className="text-[10px] text-cyanTwin shrink-0">Loading…</span>
          )}
        </div>
        {scenarioError && (
          <div className="text-[11px] text-comfortRed mt-1 truncate" role="alert">
            {scenarioError}
          </div>
        )}
        {dropdownOpen && filtered.length > 0 && (
          <ul
            role="listbox"
            className="rl-panel absolute left-0 right-0 mt-1 max-h-64 overflow-y-auto p-1 z-50"
          >
            {filtered.map((s) => (
              <li key={s.scenario_id}>
                <button
                  type="button"
                  onMouseDown={() => {
                    setScenarioId(s.scenario_id);
                    setDropdownOpen(false);
                  }}
                  className={`w-full text-left px-2.5 py-1.5 rounded-lg text-xs font-mono flex items-center justify-between transition ${
                    s.scenario_id === scenarioId
                      ? "bg-cyanTwin/20 text-cyanTwin"
                      : "hover:bg-slate-500/10"
                  }`}
                >
                  <span>
                    {s.scenario_id} · Cl {s.road_class} · {Math.round(s.speed_kmh)} km/h ·{" "}
                    {s.damping_setting}
                  </span>
                  <span className="text-[10px] text-[var(--rl-muted)]">
                    aw {s.aw_true.toFixed(2)}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>

      {/* Mode, Quality, FPS, Theme Controls */}
      <div className="flex flex-wrap items-center gap-2">
        <div
          className="rl-surface p-0.5 flex items-center text-xs"
          role="group"
          aria-label="Simulation mode"
        >
          <button
            type="button"
            onClick={() => setMode("playback")}
            className={`px-2.5 py-1 rounded-md font-medium transition ${
              mode === "playback"
                ? "bg-cyanTwin text-slate-950"
                : "text-[var(--rl-muted)] hover:text-[var(--rl-text)]"
            }`}
          >
            Playback
          </button>
          <button
            type="button"
            onClick={() => setMode("live")}
            className={`px-2.5 py-1 rounded-md font-medium transition ${
              mode === "live"
                ? "bg-cyanTwin text-slate-950"
                : "text-[var(--rl-muted)] hover:text-[var(--rl-text)]"
            }`}
          >
            Live
          </button>
        </div>

        <button
          type="button"
          onClick={toggleQuality}
          aria-label="Toggle render quality"
          className="rl-surface px-2.5 py-1.5 text-xs flex items-center gap-1.5 hover:border-cyanTwin/40 transition"
        >
          <Sparkles className="h-3.5 w-3.5 text-cyanTwin" />
          <span>{quality === "high" ? "High" : "Low"}</span>
        </button>

        <button
          type="button"
          onClick={() => setShowFps(!showFps)}
          aria-label="Toggle FPS counter"
          aria-pressed={showFps}
          className={`rl-surface px-2.5 py-1.5 text-xs flex items-center gap-1.5 transition ${
            showFps ? "border-cyanTwin/50 text-cyanTwin" : "text-[var(--rl-muted)]"
          }`}
        >
          <Gauge className="h-3.5 w-3.5" />
          <span>FPS</span>
        </button>

        <button
          type="button"
          onClick={toggleTheme}
          aria-label="Toggle dark or studio white theme"
          className="rl-surface px-2.5 py-1.5 text-xs flex items-center gap-1.5 hover:border-cyanTwin/40 transition"
        >
          {theme === "dark" ? (
            <>
              <Sun className="h-3.5 w-3.5 text-amberSensor" />
              <span>Studio</span>
            </>
          ) : (
            <>
              <Moon className="h-3.5 w-3.5 text-cyanTwin" />
              <span>Dark</span>
            </>
          )}
        </button>
      </div>
    </header>
  );
}
