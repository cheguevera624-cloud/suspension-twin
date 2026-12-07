import React, { useEffect } from "react";
import { AnimatePresence, motion, useSpring, useTransform } from "framer-motion";
import { CheckCircle2, ShieldAlert } from "lucide-react";
import type { PredictResponse } from "../../api/client";
import ShapExplanation from "../ShapExplanation";

interface ComfortGaugePanelProps {
  prediction: PredictResponse | null;
  loading: boolean;
  mode: "playback" | "live";
  recordedAw?: number;
}

const MAX_AW = 3.0;

const ZONES = [
  { max: 0.315, color: "#38bdf8" },
  { max: 0.63, color: "#22c55e" },
  { max: 1.0, color: "#f59e0b" },
  { max: 1.6, color: "#f97316" },
  { max: MAX_AW, color: "#ef4444" },
];

function polarToCartesian(cx: number, cy: number, r: number, angleDeg: number) {
  const rad = ((angleDeg - 180) * Math.PI) / 180;
  return {
    x: cx + r * Math.cos(rad),
    y: cy + r * Math.sin(rad),
  };
}

function describeArc(cx: number, cy: number, r: number, startDeg: number, endDeg: number) {
  const start = polarToCartesian(cx, cy, r, startDeg);
  const end = polarToCartesian(cx, cy, r, endDeg);
  const largeArc = endDeg - startDeg <= 180 ? "0" : "1";
  return `M ${start.x} ${start.y} A ${r} ${r} 0 ${largeArc} 1 ${end.x} ${end.y}`;
}

export default function ComfortGaugePanel({
  prediction,
  loading,
  mode,
  recordedAw,
}: ComfortGaugePanelProps) {
  const awVal = prediction?.aw_pred ?? 0;
  const clampedNorm = Math.max(0, Math.min(1, awVal / MAX_AW));
  const springNorm = useSpring(clampedNorm, { stiffness: 120, damping: 18, mass: 0.8 });
  const needleRotate = useTransform(springNorm, [0, 1], [-90, 90]);

  useEffect(() => {
    springNorm.set(clampedNorm);
  }, [clampedNorm, springNorm]);

  const loPct = prediction ? Math.max(0, Math.min(180, (prediction.ci_lower / MAX_AW) * 180)) : 0;
  const hiPct = prediction ? Math.max(0, Math.min(180, (prediction.ci_upper / MAX_AW) * 180)) : 0;

  return (
    <div className="flex flex-col gap-3">
      <div className="rl-surface p-3 flex flex-col gap-2">
        <div className="flex items-center justify-between text-xs">
          <span className="text-[var(--rl-muted)]">Comfort Gauge (90% Conformal CI)</span>
          {prediction ? (
            <motion.span
              key={prediction.supported ? "sup" : "unsup"}
              animate={
                prediction.supported
                  ? { scale: [1, 1.04, 1], opacity: [0.92, 1, 0.92] }
                  : { x: [0, -4, 4, -3, 3, 0] }
              }
              transition={
                prediction.supported
                  ? { duration: 2.2, repeat: Infinity, ease: "easeInOut" }
                  : { duration: 0.45 }
              }
              className={`px-2 py-0.5 rounded-full text-[11px] font-semibold inline-flex items-center gap-1 ${
                prediction.supported
                  ? "bg-comfortGreen/15 text-comfortGreen border border-comfortGreen/30"
                  : "bg-comfortRed/15 text-comfortRed border border-comfortRed/30"
              }`}
            >
              {prediction.supported ? (
                <CheckCircle2 className="h-3 w-3" />
              ) : (
                <ShieldAlert className="h-3 w-3" />
              )}
              {prediction.supported ? "Supported" : "Unsupported"}
            </motion.span>
          ) : (
            <span className="text-[11px] text-[var(--rl-muted)]">
              {loading ? "Predicting…" : "—"}
            </span>
          )}
        </div>

        {/* Semicircle Gauge with Framer Motion Spring Needle */}
        <div className="relative w-full flex flex-col items-center pt-1">
          <svg viewBox="0 0 220 124" className="w-full max-w-[230px] overflow-visible">
            {ZONES.map((z, idx) => {
              const prevMax = idx === 0 ? 0 : ZONES[idx - 1].max;
              const a0 = (prevMax / MAX_AW) * 180;
              const a1 = (z.max / MAX_AW) * 180;
              return (
                <path
                  key={idx}
                  d={describeArc(110, 108, 84, a0, a1)}
                  fill="none"
                  stroke={z.color}
                  strokeWidth={11}
                  strokeOpacity={0.35}
                />
              );
            })}

            {/* Conformal Interval Arc */}
            {prediction && hiPct > loPct && (
              <path
                d={describeArc(110, 108, 84, loPct, hiPct)}
                fill="none"
                stroke="#22d3ee"
                strokeWidth={13}
                strokeOpacity={0.85}
                strokeLinecap="round"
              />
            )}

            {/* Spring-driven Needle */}
            <motion.g
              style={{
                originX: "110px",
                originY: "108px",
                rotate: needleRotate,
              }}
            >
              <line
                x1="110"
                y1="108"
                x2="110"
                y2="34"
                stroke="#e2e8f0"
                strokeWidth={2.6}
                strokeLinecap="round"
              />
              <circle cx="110" cy="108" r="6" fill="#22d3ee" />
            </motion.g>
          </svg>

          <div className="flex flex-col items-center -mt-2 w-full">
            {mode === "playback" && typeof recordedAw === "number" ? (
              <div className="grid grid-cols-2 gap-3 w-full max-w-[260px] text-center">
                <div className="rounded-lg bg-slate-500/10 px-2 py-1">
                  <div className="text-[10px] uppercase text-[var(--rl-muted)]">Recorded aw</div>
                  <div className="text-lg font-mono font-bold text-amberSensor">
                    {recordedAw.toFixed(3)}
                  </div>
                </div>
                <div className="rounded-lg bg-cyanTwin/10 px-2 py-1">
                  <div className="text-[10px] uppercase text-[var(--rl-muted)]">Predicted aw</div>
                  <div className="text-lg font-mono font-bold text-cyanTwin">
                    {prediction ? prediction.aw_pred.toFixed(3) : "—"}
                  </div>
                </div>
              </div>
            ) : (
              <div className="text-2xl font-mono font-bold text-cyanTwin">
                {prediction ? `${prediction.aw_pred.toFixed(3)} m/s²` : "—"}
              </div>
            )}
            <AnimatePresence mode="wait">
              <motion.div
                key={prediction?.comfort_class ?? "none"}
                initial={{ opacity: 0, y: 4 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -4 }}
                transition={{ duration: 0.2 }}
                className="text-xs font-medium capitalize text-[var(--rl-text)] mt-0.5"
              >
                {prediction ? prediction.comfort_class : "Awaiting /predict"}
              </motion.div>
            </AnimatePresence>
            {prediction && (
              <div className="text-[11px] font-mono text-[var(--rl-muted)] mt-1">
                90% CI [{prediction.ci_lower.toFixed(3)}, {prediction.ci_upper.toFixed(3)}] · d²=
                {prediction.maha_dist.toFixed(1)}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* SHAP Feature Attribution */}
      <ShapExplanation
        shapTop={prediction?.shap_top}
        baseValue={prediction?.shap_base_value}
      />
    </div>
  );
}
