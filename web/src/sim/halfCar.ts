import { SIM_CONFIG, type DampingSetting } from "./config.ts";

export interface HalfCarParams {
  sprungMassKg: number;
  pitchInertiaKgM2: number;
  unsprungMassFrontKg: number;
  unsprungMassRearKg: number;
  cgToFrontM: number;
  cgToRearM: number;
  suspensionStiffnessNm: number;
  suspensionDampingNsm: number;
  tireStiffnessNm: number;
  tireDampingNsm: number;
  progressiveBeta: number;
  bumpStopClearanceM: number;
  bumpStopStiffnessNm: number;
  compressionRatio: number;
  reboundRatio: number;
  skyhookEnabled: boolean;
  skyhookDampingNsm: number;
  skyhookMinPassiveNsm: number;
}

export interface HalfCarResult {
  timeS: Float64Array;
  zS: Float64Array;
  thetaRad: Float64Array;
  zUf: Float64Array;
  zUr: Float64Array;
  bodyAccMs2: Float64Array;
  frontSuspTravelM: Float64Array;
  rearSuspTravelM: Float64Array;
  roadElevationM: Float64Array;
}

export function buildHalfCarParams(
  qcSprungMassKg: number = SIM_CONFIG.vehicle.sprungMassNominalKg,
  dampingSetting: DampingSetting = "medium",
  nonlinear: boolean = true,
  skyhook: boolean = false
): HalfCarParams {
  return {
    sprungMassKg: 2.0 * qcSprungMassKg,
    pitchInertiaKgM2: 900.0,
    unsprungMassFrontKg: SIM_CONFIG.vehicle.unsprungMassKg,
    unsprungMassRearKg: SIM_CONFIG.vehicle.unsprungMassKg,
    cgToFrontM: 1.15,
    cgToRearM: 1.15,
    suspensionStiffnessNm: SIM_CONFIG.vehicle.suspensionStiffnessNm,
    suspensionDampingNsm: SIM_CONFIG.vehicle.dampingSettings[dampingSetting],
    tireStiffnessNm: SIM_CONFIG.vehicle.tireStiffnessNm,
    tireDampingNsm: SIM_CONFIG.vehicle.tireDampingNsm,
    progressiveBeta: nonlinear ? 80.0 : 0.0,
    bumpStopClearanceM: 0.065,
    bumpStopStiffnessNm: nonlinear ? 120000.0 : 0.0,
    compressionRatio: nonlinear ? 0.75 : 1.0,
    reboundRatio: nonlinear ? 1.25 : 1.0,
    skyhookEnabled: skyhook,
    skyhookDampingNsm: 3500.0,
    skyhookMinPassiveNsm: 400.0,
  };
}

function cornerForce(d: number, dDot: number, zCornerDot: number, p: HalfCarParams): number {
  const fSpring = -p.suspensionStiffnessNm * d * (1.0 + p.progressiveBeta * d * d);
  let fBump = 0.0;
  if (p.bumpStopStiffnessNm > 0.0 && Math.abs(d) > p.bumpStopClearanceM) {
    fBump = -p.bumpStopStiffnessNm * Math.sign(d) * (Math.abs(d) - p.bumpStopClearanceM);
  }
  let fDamp = 0.0;
  if (p.skyhookEnabled) {
    fDamp =
      zCornerDot * dDot > 0.0
        ? -p.skyhookDampingNsm * zCornerDot
        : -p.skyhookMinPassiveNsm * dDot;
  } else {
    const cEff =
      p.suspensionDampingNsm * (dDot < 0.0 ? p.compressionRatio : p.reboundRatio);
    fDamp = -cEff * dDot;
  }
  return fSpring + fBump + fDamp;
}

export function simulateHalfCarRK4(
  timeS: ArrayLike<number>,
  zRFront: ArrayLike<number>,
  zRDotFront: ArrayLike<number>,
  speedKmh: number,
  params: HalfCarParams,
  symmetricRoad: boolean = false
): HalfCarResult {
  const n = timeS.length;
  const dt = timeS[1] - timeS[0];
  const wheelbase = params.cgToFrontM + params.cgToRearM;
  const speedMs = Math.max(speedKmh / 3.6, 1e-3);
  const delaySteps = symmetricRoad ? 0.0 : wheelbase / speedMs / dt;

  const sampleRear = (arr: ArrayLike<number>, kFloat: number, fallback: number): number => {
    const pos = kFloat - delaySteps;
    if (pos <= 0.0) return fallback;
    if (pos >= n - 1) return arr[n - 1];
    const i = Math.floor(pos);
    const frac = pos - i;
    return arr[i] + frac * (arr[i + 1] - arr[i]);
  };

  const zS = new Float64Array(n);
  const theta = new Float64Array(n);
  const zUf = new Float64Array(n);
  const zUr = new Float64Array(n);
  const bodyAcc = new Float64Array(n);
  const frontTravel = new Float64Array(n);
  const rearTravel = new Float64Array(n);
  const roadOut = new Float64Array(n);
  const timeOut = new Float64Array(n);

  const y = new Float64Array(8); // [zs, zs_dot, th, th_dot, zuf, zuf_dot, zur, zur_dot]
  const k1 = new Float64Array(8);
  const k2 = new Float64Array(8);
  const k3 = new Float64Array(8);
  const k4 = new Float64Array(8);
  const tmp = new Float64Array(8);

  const rhs = (
    s: Float64Array,
    zrf: number,
    zrdf: number,
    zrr: number,
    zrdr: number,
    out: Float64Array
  ) => {
    const zs = s[0],
      zsDot = s[1],
      th = s[2],
      thDot = s[3],
      zuf = s[4],
      zufDot = s[5],
      zur = s[6],
      zurDot = s[7];

    const zsf = zs + params.cgToFrontM * th;
    const zsfDot = zsDot + params.cgToFrontM * thDot;
    const zsr = zs - params.cgToRearM * th;
    const zsrDot = zsDot - params.cgToRearM * thDot;

    const ff = cornerForce(zsf - zuf, zsfDot - zufDot, zsfDot, params);
    const fr = cornerForce(zsr - zur, zsrDot - zurDot, zsrDot, params);
    const ftf = -params.tireStiffnessNm * (zuf - zrf) - params.tireDampingNsm * (zufDot - zrdf);
    const ftr = -params.tireStiffnessNm * (zur - zrr) - params.tireDampingNsm * (zurDot - zrdr);

    out[0] = zsDot;
    out[1] = (ff + fr) / params.sprungMassKg;
    out[2] = thDot;
    out[3] = (params.cgToFrontM * ff - params.cgToRearM * fr) / params.pitchInertiaKgM2;
    out[4] = zufDot;
    out[5] = (-ff + ftf) / params.unsprungMassFrontKg;
    out[6] = zurDot;
    out[7] = (-fr + ftr) / params.unsprungMassRearKg;
  };

  for (let k = 0; k < n; k++) {
    timeOut[k] = timeS[k];
    roadOut[k] = zRFront[k];
    zS[k] = y[0];
    theta[k] = y[2];
    zUf[k] = y[4];
    zUr[k] = y[6];

    const zsf = y[0] + params.cgToFrontM * y[2];
    const zsfDot = y[1] + params.cgToFrontM * y[3];
    const zsr = y[0] - params.cgToRearM * y[2];
    const zsrDot = y[1] - params.cgToRearM * y[3];
    frontTravel[k] = zsf - y[4];
    rearTravel[k] = zsr - y[6];
    const ff = cornerForce(zsf - y[4], zsfDot - y[5], zsfDot, params);
    const fr = cornerForce(zsr - y[6], zsrDot - y[7], zsrDot, params);
    bodyAcc[k] = (ff + fr) / params.sprungMassKg;

    if (k === n - 1) break;

    const zrf0 = zRFront[k],
      zrdf0 = zRDotFront[k];
    const zrf1 = zRFront[k + 1],
      zrdf1 = zRDotFront[k + 1];
    const zrfm = 0.5 * (zrf0 + zrf1),
      zrdfm = 0.5 * (zrdf0 + zrdf1);

    const zrr0 = sampleRear(zRFront, k, zRFront[0]);
    const zrdr0 = sampleRear(zRDotFront, k, 0.0);
    const zrrm = sampleRear(zRFront, k + 0.5, zRFront[0]);
    const zrdrm = sampleRear(zRDotFront, k + 0.5, 0.0);
    const zrr1 = sampleRear(zRFront, k + 1, zRFront[0]);
    const zrdr1 = sampleRear(zRDotFront, k + 1, 0.0);

    rhs(y, zrf0, zrdf0, zrr0, zrdr0, k1);
    for (let j = 0; j < 8; j++) tmp[j] = y[j] + 0.5 * dt * k1[j];
    rhs(tmp, zrfm, zrdfm, zrrm, zrdrm, k2);
    for (let j = 0; j < 8; j++) tmp[j] = y[j] + 0.5 * dt * k2[j];
    rhs(tmp, zrfm, zrdfm, zrrm, zrdrm, k3);
    for (let j = 0; j < 8; j++) tmp[j] = y[j] + dt * k3[j];
    rhs(tmp, zrf1, zrdf1, zrr1, zrdr1, k4);

    for (let j = 0; j < 8; j++) {
      y[j] += (dt / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
    }
  }

  return {
    timeS: timeOut,
    zS,
    thetaRad: theta,
    zUf,
    zUr,
    bodyAccMs2: bodyAcc,
    frontSuspTravelM: frontTravel,
    rearSuspTravelM: rearTravel,
    roadElevationM: roadOut,
  };
}
