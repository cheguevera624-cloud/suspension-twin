import React from "react";
import { motion } from "framer-motion";
import { Check, Sliders, Sparkles } from "lucide-react";
import type { RecommendResponse } from "../../api/client";
import { DAMPER_COLORS } from "../../config/rideLabColors";
import { useRideLabStore } from "../../store/useRideLabStore";

interface RecommenderPanelProps {
  recommendation: RecommendResponse | null;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
}

export default function RecommenderPanel({
  recommendation,
  loading,
  error,
  onRetry,
}: RecommenderPanelProps) {
  const { selectedDamping, setSelectedDamping } = useRideLabStore();

  if (loading && !recommendation) {
    return (
      <div className="rl-surface p-4 text-xs text-[var(--rl-muted)] text-center">
        Evaluating Soft, Medium, and Firm damping options…
      </div>
    );
  }

  if (error && !recommendation) {
    return (
      <div className="rl-surface p-4 flex flex-col items-center gap-2 text-center">
        <span className="text-xs text-comfortRed">{error}</span>
        <button
          type="button"
          onClick={onRetry}
          className="px-3 py-1 rounded-md text-xs bg-cyanTwin text-slate-950 font-medium"
        >
          Retry
        </button>
      </div>
    );
  }

  if (!recommendation || recommendation.options.length === 0) {
    return (
      <div className="rl-surface p-4 text-xs text-[var(--rl-muted)] text-center">
        No damping recommendations available yet.
      </div>
    );
  }

  const maxUpper = Math.max(...recommendation.options.map((o) => o.ci_upper), 1.0);

  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex items-center justify-between text-xs px-0.5">
        <span className="text-[var(--rl-muted)] flex items-center gap-1.5">
          <Sliders className="h-3.5 w-3.5 text-cyanTwin" />
          Damping Recommender (Lowest UCB)
        </span>
        <span className="font-mono text-[11px] text-cyanTwin">
          Best: {recommendation.recommended_damping}
        </span>
      </div>

      {recommendation.options.map((opt) => {
        const isBest = opt.damping_setting === recommendation.recommended_damping;
        const isActive = opt.damping_setting === selectedDamping;
        const loPct = Math.max(0, (opt.ci_lower / maxUpper) * 100);
        const hiPct = Math.min(100, (opt.ci_upper / maxUpper) * 100);
        const predPct = Math.min(100, (opt.aw_pred / maxUpper) * 100);
        const accent = DAMPER_COLORS[opt.damping_setting];

        return (
          <motion.button
            key={opt.damping_setting}
            type="button"
            onClick={() => setSelectedDamping(opt.damping_setting)}
            initial={false}
            animate={{ y: isBest ? -2 : 0 }}
            whileHover={{ y: -3 }}
            transition={{ type: "spring", stiffness: 260, damping: 20 }}
            className={`relative overflow-hidden w-full text-left p-3 rounded-xl border transition flex flex-col gap-2 ${
              isBest
                ? "border-comfortGreen/60 bg-comfortGreen/10"
                : isActive
                  ? "border-cyanTwin/60 bg-cyanTwin/10"
                  : "border-[var(--rl-border)] bg-[var(--rl-surface)] hover:border-cyanTwin/40"
            }`}
          >
            {isBest && (
              <motion.div
                aria-hidden
                initial={{ x: "-100%" }}
                animate={{ x: "200%" }}
                transition={{ duration: 2.2, repeat: Infinity, repeatDelay: 2.5, ease: "easeInOut" }}
                className="pointer-events-none absolute inset-y-0 w-1/3 bg-gradient-to-r from-transparent via-white/10 to-transparent"
              />
            )}

            <div className="flex items-center justify-between text-xs">
              <span className="flex items-center gap-1.5 font-semibold capitalize">
                <span
                  className="h-2.5 w-2.5 rounded-full inline-block"
                  style={{ backgroundColor: accent }}
                />
                {opt.damping_setting}
                {isBest && (
                  <span className="inline-flex items-center gap-0.5 text-[10px] px-1.5 py-0.5 rounded-full bg-comfortGreen/20 text-comfortGreen font-medium">
                    <Sparkles className="h-2.5 w-2.5" />
                    Recommended
                  </span>
                )}
              </span>

              <span className="font-mono text-[11px] flex items-center gap-1.5">
                {opt.aw_pred.toFixed(3)} m/s²
                {isActive && <Check className="h-3.5 w-3.5 text-cyanTwin" />}
              </span>
            </div>

            {/* Conformal Interval Bar */}
            <div className="relative h-2 rounded-full bg-slate-500/20 overflow-hidden">
              <div
                className="absolute top-0 bottom-0 rounded-full opacity-55"
                style={{
                  left: `${loPct}%`,
                  width: `${Math.max(3, hiPct - loPct)}%`,
                  backgroundColor: accent,
                }}
              />
              <div
                className="absolute top-0 bottom-0 w-1 rounded-full bg-white"
                style={{ left: `${predPct}%` }}
              />
            </div>

            <div className="flex justify-between text-[10px] font-mono text-[var(--rl-muted)]">
              <span>
                90% CI [{opt.ci_lower.toFixed(3)}, {opt.ci_upper.toFixed(3)}]
              </span>
              <span className="capitalize">{opt.comfort_class}</span>
            </div>
          </motion.button>
        );
      })}
    </div>
  );
}
