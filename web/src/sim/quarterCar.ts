import { SIM_CONFIG, type DampingSetting } from "./config.ts";

export interface QuarterCarParams {
  sprungMassKg: number;
  unsprungMassKg: number;
  suspensionStiffnessNm: number;
  suspensionDampingNsm: number;
  tireStiffnessNm: number;
  tireDampingNsm: number;
}

export interface QuarterCarResult {
  timeS: Float64Array;
  roadElevationM: Float64Array;
  bodyAccMs2: Float64Array;
  wheelAccMs2: Float64Array;
  suspensionTravelM: Float64Array;
  zS: Float64Array;
  zU: Float64Array;
}

export function buildQuarterCarParams(
  sprungMassKg: number = SIM_CONFIG.vehicle.sprungMassNominalKg,
  dampingSetting: DampingSetting = "medium"
): QuarterCarParams {
  return {
    sprungMassKg,
    unsprungMassKg: SIM_CONFIG.vehicle.unsprungMassKg,
    suspensionStiffnessNm: SIM_CONFIG.vehicle.suspensionStiffnessNm,
    suspensionDampingNsm: SIM_CONFIG.vehicle.dampingSettings[dampingSetting],
    tireStiffnessNm: SIM_CONFIG.vehicle.tireStiffnessNm,
    tireDampingNsm: SIM_CONFIG.vehicle.tireDampingNsm,
  };
}

function computeAccelerations(
  zs: number,
  zsDot: number,
  zu: number,
  zuDot: number,
  zr: number,
  zrDot: number,
  p: QuarterCarParams
): [number, number] {
  const fSusp =
    -p.suspensionStiffnessNm * (zs - zu) - p.suspensionDampingNsm * (zsDot - zuDot);
  const fTire = -p.tireStiffnessNm * (zu - zr) - p.tireDampingNsm * (zuDot - zrDot);
  const zsDdot = fSusp / p.sprungMassKg;
  const zuDdot = (-fSusp + fTire) / p.unsprungMassKg;
  return [zsDdot, zuDdot];
}

export function simulateQuarterCarRK4(
  timeS: ArrayLike<number>,
  zR: ArrayLike<number>,
  zRDot: ArrayLike<number>,
  params: QuarterCarParams
): QuarterCarResult {
  const n = timeS.length;
  const dt = timeS[1] - timeS[0];

  const zS = new Float64Array(n);
  const zU = new Float64Array(n);
  const bodyAcc = new Float64Array(n);
  const wheelAcc = new Float64Array(n);
  const suspTravel = new Float64Array(n);
  const roadOut = new Float64Array(n);
  const timeOut = new Float64Array(n);

  let y0 = 0.0;
  let y1 = 0.0;
  let y2 = 0.0;
  let y3 = 0.0;

  const rhs = (
    s0: number,
    s1: number,
    s2: number,
    s3: number,
    zr: number,
    zrDot: number
  ): [number, number, number, number] => {
    const [aS, aU] = computeAccelerations(s0, s1, s2, s3, zr, zrDot, params);
    return [s1, aS, s3, aU];
  };

  for (let k = 0; k < n; k++) {
    timeOut[k] = timeS[k];
    roadOut[k] = zR[k];
    zS[k] = y0;
    zU[k] = y2;
    suspTravel[k] = y0 - y2;
    const [aS, aU] = computeAccelerations(y0, y1, y2, y3, zR[k], zRDot[k], params);
    bodyAcc[k] = aS;
    wheelAcc[k] = aU;

    if (k === n - 1) break;

    const zr0 = zR[k];
    const zrd0 = zRDot[k];
    const zr1 = zR[k + 1];
    const zrd1 = zRDot[k + 1];
    const zrm = 0.5 * (zr0 + zr1);
    const zrdm = 0.5 * (zrd0 + zrd1);

    const k1 = rhs(y0, y1, y2, y3, zr0, zrd0);
    const k2 = rhs(
      y0 + 0.5 * dt * k1[0],
      y1 + 0.5 * dt * k1[1],
      y2 + 0.5 * dt * k1[2],
      y3 + 0.5 * dt * k1[3],
      zrm,
      zrdm
    );
    const k3 = rhs(
      y0 + 0.5 * dt * k2[0],
      y1 + 0.5 * dt * k2[1],
      y2 + 0.5 * dt * k2[2],
      y3 + 0.5 * dt * k2[3],
      zrm,
      zrdm
    );
    const k4 = rhs(
      y0 + dt * k3[0],
      y1 + dt * k3[1],
      y2 + dt * k3[2],
      y3 + dt * k3[3],
      zr1,
      zrd1
    );

    y0 += (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]);
    y1 += (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]);
    y2 += (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]);
    y3 += (dt / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]);
  }

  return {
    timeS: timeOut,
    roadElevationM: roadOut,
    bodyAccMs2: bodyAcc,
    wheelAccMs2: wheelAcc,
    suspensionTravelM: suspTravel,
    zS,
    zU,
  };
}
