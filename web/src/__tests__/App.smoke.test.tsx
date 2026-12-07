// @vitest-environment jsdom
import "@testing-library/jest-dom/vitest";
import React from "react";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";

vi.mock("../components/scene/RideLabViewport", () => ({
  default: () => <div data-testid="mock-viewport">Mock 3D Viewport</div>,
}));

vi.mock("../components/viz/UPlotSyncedCharts", () => ({
  default: () => <div data-testid="mock-uplot">Mock uPlot Charts</div>,
}));

const MOCK_SCENARIOS = [
  {
    scenario_id: "scenario_0000",
    road_class: "C",
    speed_kmh: 60,
    sprung_mass_kg: 300,
    damping_setting: "medium",
    aw_true: 0.55,
    supported: true,
  },
  {
    scenario_id: "scenario_0001",
    road_class: "D",
    speed_kmh: 85,
    sprung_mass_kg: 350,
    damping_setting: "firm",
    aw_true: 1.12,
    supported: false,
  },
];

describe("Ride Lab App smoke tests", () => {
  beforeEach(() => {
    window.localStorage.clear();
    // Mock Web Worker
    (globalThis as unknown as { Worker: unknown }).Worker = class {
      onmessage: ((e: MessageEvent) => void) | null = null;
      postMessage() {}
      terminate() {}
    };
    (globalThis as unknown as { ResizeObserver: unknown }).ResizeObserver = class {
      observe() {}
      disconnect() {}
    };
    Object.defineProperty(window, "matchMedia", {
      writable: true,
      value: vi.fn().mockImplementation((query: string) => ({
        matches: false,
        media: query,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      })),
    });
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("populates scenario picker, toggles play/pause, and persists theme", async () => {
    globalThis.fetch = vi.fn().mockImplementation((url: string) => {
      if (url.endsWith("/scenarios")) {
        return Promise.resolve({
          ok: true,
          json: async () => MOCK_SCENARIOS,
        });
      }
      if (url.includes("/playback/")) {
        return Promise.resolve({
          ok: true,
          json: async () => ({
            scenario_id: "scenario_0000",
            sample_rate_hz: 100,
            time_s: [0, 0.01],
            raw_body_acc: [0, 0.1],
            processed_body_acc: [0, 0.1],
            fused_body_acc: [0, 0.1],
            raw_suspension_travel: [0, 0.01],
            processed_suspension_travel: [0, 0.01],
            fused_suspension_travel: [0, 0.01],
            fused_body_disp: [0, 0.002],
            fused_wheel_disp: [0, 0.001],
            fused_road_elevation: [0, 0.001],
            fused_road_std: [0.002, 0.002],
            true_road_elevation: [0, 0.001],
            twin_body_acc: [0, 0.09],
            dropout_mask: [false, false],
            anomaly_mask: [false, false],
          }),
        });
      }
      if (url.endsWith("/predict")) {
        return Promise.resolve({
          ok: true,
          json: async () => ({
            road_class: "C",
            speed_kmh: 60,
            sprung_mass_kg: 300,
            damping_setting: "medium",
            aw_pred: 0.56,
            ci_lower: 0.5,
            ci_upper: 0.62,
            sigma: 0.03,
            supported: true,
            maha_dist: 1.2,
            comfort_class: "a little uncomfortable",
          }),
        });
      }
      if (url.endsWith("/recommend")) {
        return Promise.resolve({
          ok: true,
          json: async () => ({
            road_class: "C",
            speed_kmh: 60,
            sprung_mass_kg: 300,
            recommended_damping: "medium",
            supported: true,
            options: [],
          }),
        });
      }
      return Promise.resolve({ ok: false, status: 404 });
    }) as unknown as typeof fetch;

    render(<App />);

    const searchInput = screen.getByLabelText("Search scenarios") as HTMLInputElement;
    await waitFor(() => {
      expect(searchInput.value).toContain("scenario_0000");
    });

    // Play/Pause toggle
    const pauseBtn = screen.getByLabelText("Pause playback");
    fireEvent.click(pauseBtn);
    expect(screen.getByLabelText("Play playback")).toBeInTheDocument();

    // Theme toggle persists to localStorage
    const themeBtn = screen.getByLabelText("Toggle dark or studio white theme");
    fireEvent.click(themeBtn);
    expect(window.localStorage.getItem("ridelab-theme")).toBe("studio");
    expect(document.documentElement.classList.contains("theme-studio")).toBe(true);
  });

  it("shows Backend offline banner when API fails", async () => {
    globalThis.fetch = vi
      .fn()
      .mockRejectedValue(new Error("Network down")) as unknown as typeof fetch;

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText(/Backend offline/i)).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /Retry/i })).toBeInTheDocument();
  });
});
