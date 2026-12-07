import { SIM_CONFIG } from "./config.ts";

interface Biquad {
  b0: number;
  b1: number;
  b2: number;
  a1: number;
  a2: number;
}

/**
 * Bilinear transform of a continuous-time biquad:
 *   H(s) = (B2*s^2 + B1*s + B0) / (A2*s^2 + A1*s + A0)
 * using s = c * (1 - z^-1) / (1 + z^-1) where c = 2 * fs.
 */
function bilinearBiquad(
  B2: number,
  B1: number,
  B0: number,
  A2: number,
  A1: number,
  A0: number,
  fs: number
): Biquad {
  const c = 2.0 * fs;
  const c2 = c * c;

  const num0 = B2 * c2 + B1 * c + B0;
  const num1 = -2.0 * B2 * c2 + 2.0 * B0;
  const num2 = B2 * c2 - B1 * c + B0;

  const den0 = A2 * c2 + A1 * c + A0;
  const den1 = -2.0 * A2 * c2 + 2.0 * A0;
  const den2 = A2 * c2 - A1 * c + A0;

  return {
    b0: num0 / den0,
    b1: num1 / den0,
    b2: num2 / den0,
    a1: den1 / den0,
    a2: den2 / den0,
  };
}

export function designWkSos(fs: number = 1000.0): Biquad[] {
  const w1 = 2.0 * Math.PI * 0.4;
  const q1 = Math.SQRT1_2;
  const w2 = 2.0 * Math.PI * 100.0;
  const q2 = Math.SQRT1_2;
  const w3 = 2.0 * Math.PI * 12.5;
  const w4 = 2.0 * Math.PI * 12.5;
  const q4 = 0.63;
  const w5 = 2.0 * Math.PI * 2.37;
  const q5 = 0.91;
  const w6 = 2.0 * Math.PI * 3.35;
  const q6 = 0.91;

  // 1. Band-limiting high-pass: s^2 / (s^2 + (w1/q1)*s + w1^2)
  const hp = bilinearBiquad(1.0, 0.0, 0.0, 1.0, w1 / q1, w1 * w1, fs);
  // 2. Band-limiting low-pass: w2^2 / (s^2 + (w2/q2)*s + w2^2)
  const lp = bilinearBiquad(0.0, 0.0, w2 * w2, 1.0, w2 / q2, w2 * w2, fs);
  // 3. a-v transition: (w4^2 / w3) * (s + w3) / (s^2 + (w4/q4)*s + w4^2)
  const avGain = (w4 * w4) / w3;
  const av = bilinearBiquad(0.0, avGain, avGain * w3, 1.0, w4 / q4, w4 * w4, fs);
  // 4. Upward step: (s^2 + (w5/q5)*s + w5^2) / (s^2 + (w6/q6)*s + w6^2)
  const up = bilinearBiquad(1.0, w5 / q5, w5 * w5, 1.0, w6 / q6, w6 * w6, fs);

  return [hp, lp, av, up];
}

export function applyWkFilter(accel: ArrayLike<number>, fs: number = 1000.0): Float64Array {
  const n = accel.length;
  const sections = designWkSos(fs);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = accel[i];

  for (const sec of sections) {
    let z1 = 0.0;
    let z2 = 0.0;
    for (let i = 0; i < n; i++) {
      const x = out[i];
      const y = sec.b0 * x + z1;
      z1 = sec.b1 * x - sec.a1 * y + z2;
      z2 = sec.b2 * x - sec.a2 * y;
      out[i] = y;
    }
  }
  return out;
}

export function weightedRms(accel: ArrayLike<number>, fs: number = 1000.0): number {
  const awSig = applyWkFilter(accel, fs);
  let sumSq = 0.0;
  for (let i = 0; i < awSig.length; i++) {
    sumSq += awSig[i] * awSig[i];
  }
  return Math.sqrt(sumSq / Math.max(awSig.length, 1));
}

export function slidingWindowWeightedRms(
  accel: ArrayLike<number>,
  fs: number = 1000.0,
  windowS: number = 2.0
): Float64Array {
  const awSig = applyWkFilter(accel, fs);
  const n = awSig.length;
  const out = new Float64Array(n);
  const winLen = Math.max(1, Math.round(fs * windowS));
  let runSq = 0.0;
  for (let i = 0; i < n; i++) {
    runSq += awSig[i] * awSig[i];
    if (i >= winLen) {
      runSq -= awSig[i - winLen] * awSig[i - winLen];
    }
    const count = Math.min(i + 1, winLen);
    out[i] = Math.sqrt(Math.max(0.0, runSq) / count);
  }
  return out;
}

export function comfortClass(aw: number): string {
  const t = SIM_CONFIG.comfortThresholds;
  if (aw < t.notUncomfortableMax) return "not uncomfortable";
  if (aw < t.aLittleUncomfortableMax) return "a little uncomfortable";
  if (aw < t.fairlyUncomfortableMax) return "fairly uncomfortable";
  if (aw < t.uncomfortableMax) return "uncomfortable";
  if (aw < t.veryUncomfortableMax) return "very uncomfortable";
  return "extremely uncomfortable";
}
