import { SIM_CONFIG, type RoadClass } from "./config.ts";

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface RoadProfile {
  timeS: Float64Array;
  zR: Float64Array;
  zRDot: Float64Array;
}

export function generateIso8608Profile(
  roadClass: RoadClass,
  speedKmh: number,
  durationS: number = SIM_CONFIG.durationS,
  sampleRateHz: number = SIM_CONFIG.sampleRateHz,
  seed: number = SIM_CONFIG.seed
): RoadProfile {
  const { n0, w, nMin, nMax, numFrequencies, classes } = SIM_CONFIG.road;
  const gdN0 = classes[roadClass];
  const dt = 1.0 / sampleRateHz;
  const nSteps = Math.round(durationS * sampleRateHz);

  const timeS = new Float64Array(nSteps);
  for (let k = 0; k < nSteps; k++) {
    timeS[k] = k * dt;
  }

  const dn = (nMax - nMin) / (numFrequencies - 1);
  const amplitudes = new Float64Array(numFrequencies);
  const omegas = new Float64Array(numFrequencies);
  const phases = new Float64Array(numFrequencies);

  const rng = mulberry32(seed);
  const speedMs = speedKmh / 3.6;

  for (let i = 0; i < numFrequencies; i++) {
    const n = nMin + i * dn;
    const gd = gdN0 * Math.pow(n / n0, -w);
    amplitudes[i] = Math.sqrt(2.0 * gd * dn);
    omegas[i] = 2.0 * Math.PI * n * speedMs;
    phases[i] = rng() * 2.0 * Math.PI;
  }

  const zR = new Float64Array(nSteps);
  const zRDot = new Float64Array(nSteps);

  for (let k = 0; k < nSteps; k++) {
    const t = timeS[k];
    let pos = 0.0;
    let vel = 0.0;
    for (let i = 0; i < numFrequencies; i++) {
      const arg = omegas[i] * t + phases[i];
      pos += amplitudes[i] * Math.cos(arg);
      vel -= amplitudes[i] * omegas[i] * Math.sin(arg);
    }
    zR[k] = pos;
    zRDot[k] = vel;
  }

  return { timeS, zR, zRDot };
}
