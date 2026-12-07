import type { PlaybackResponse } from "../api/client";
import type { VehicleState } from "../types/vehicleState";

export interface LiveOrPlaybackData {
  time_s: number[];
  raw_body_acc?: Array<number | null>;
  fused_body_acc?: number[];
  raw_suspension_travel?: Array<number | null>;
  fused_suspension_travel?: number[];
  fused_body_disp?: number[];
  fused_wheel_disp?: number[];
  fused_rear_wheel_disp?: number[];
  fused_pitch_rad?: number[];
  fused_roll_rad?: number[];
  fused_road_elevation?: number[];
  fused_road_std?: number[];
  fused_aw?: number[];
  dropout_mask?: boolean[];
  anomaly_mask?: boolean[];
}

export interface RawGhostState {
  heave: number;
  wheelHop: number;
  isDropout: boolean;
}

export function sampleHoldInterpolated(
  arr: Array<number | null> | undefined,
  timeS: number[],
  t: number
): number {
  if (!arr || arr.length === 0 || timeS.length === 0) return 0;
  const n = Math.min(arr.length, timeS.length);
  const dt = n > 1 ? Math.max(timeS[1] - timeS[0], 1e-4) : 0.01;
  const pos = Math.max(0, Math.min(n - 1, (t - timeS[0]) / dt));
  const i0 = Math.floor(pos);
  const i1 = Math.min(n - 1, i0 + 1);
  const frac = pos - i0;

  const findLastValid = (idx: number): number => {
    for (let k = idx; k >= 0; k -= 1) {
      const v = arr[k];
      if (v !== null && v !== undefined && Number.isFinite(v)) {
        return v;
      }
    }
    return 0;
  };

  const v0 = arr[i0];
  const v1 = arr[i1];
  const valid0 = v0 !== null && v0 !== undefined && Number.isFinite(v0);
  const valid1 = v1 !== null && v1 !== undefined && Number.isFinite(v1);

  if (valid0 && valid1) {
    return (v0 as number) + frac * ((v1 as number) - (v0 as number));
  }
  if (valid0) return v0 as number;
  return findLastValid(i0);
}

export function buildVehicleStateAtTime(
  data: LiveOrPlaybackData | PlaybackResponse | null,
  t: number,
  speedKmh: number,
  awFallback: number,
  supported: boolean
): { vehicle: VehicleState; ghost: RawGhostState } {
  if (!data || !data.time_s?.length) {
    return {
      vehicle: {
        heave: 0,
        pitch: 0,
        roll: 0,
        wheelHop: [0, 0, 0, 0],
        springLength: [0.34, 0.34, 0.34, 0.34],
        damperVelocity: [0, 0, 0, 0],
        vehicleSpeed: speedKmh,
        aw: awFallback,
        supported,
        sigma: 0.005,
        isDropout: false,
        isAnomaly: false,
      },
      ghost: { heave: 0, wheelHop: 0, isDropout: false },
    };
  }

  const timeS = data.time_s;
  const n = timeS.length;
  const dt = n > 1 ? Math.max(timeS[1] - timeS[0], 1e-4) : 0.01;
  const idx = Math.max(0, Math.min(n - 1, Math.floor((t - timeS[0]) / dt)));

  const heave = sampleHoldInterpolated(data.fused_body_disp, timeS, t);
  const zUf = sampleHoldInterpolated(data.fused_wheel_disp, timeS, t);
  const zUr = data.fused_rear_wheel_disp
    ? sampleHoldInterpolated(data.fused_rear_wheel_disp, timeS, t)
    : zUf;
  const pitch = data.fused_pitch_rad
    ? sampleHoldInterpolated(data.fused_pitch_rad, timeS, t)
    : (zUf - zUr) * 0.15;
  const roll = data.fused_roll_rad
    ? sampleHoldInterpolated(data.fused_roll_rad, timeS, t)
    : 0;

  const suspF = sampleHoldInterpolated(data.fused_suspension_travel, timeS, t);
  const suspPrev = sampleHoldInterpolated(
    data.fused_suspension_travel,
    timeS,
    Math.max(timeS[0], t - dt)
  );
  const dVelF = (suspF - suspPrev) / dt;

  const baseLen = 0.34;
  const springLength: [number, number, number, number] = [
    Math.max(0.14, baseLen + suspF),
    Math.max(0.14, baseLen + suspF),
    Math.max(0.14, baseLen + heave - zUr),
    Math.max(0.14, baseLen + heave - zUr),
  ];

  const sigma = data.fused_road_std
    ? sampleHoldInterpolated(data.fused_road_std, timeS, t)
    : 0.004;
  const aw = data.fused_aw ? sampleHoldInterpolated(data.fused_aw, timeS, t) : awFallback;
  const isDropout = Boolean(data.dropout_mask?.[idx]);
  const isAnomaly = Boolean(data.anomaly_mask?.[idx]);

  // Raw ghost car driven by raw measured signals (with NaN held)
  const rawSusp = sampleHoldInterpolated(data.raw_suspension_travel, timeS, t);
  const rawAcc = sampleHoldInterpolated(data.raw_body_acc, timeS, t);

  return {
    vehicle: {
      heave,
      pitch,
      roll,
      wheelHop: [zUf, zUf, zUr, zUr],
      springLength,
      damperVelocity: [dVelF, dVelF, dVelF, dVelF],
      vehicleSpeed: speedKmh,
      aw,
      supported,
      sigma,
      isDropout,
      isAnomaly,
    },
    ghost: {
      heave: heave + rawAcc * 0.0025,
      wheelHop: zUf + (rawSusp - suspF),
      isDropout,
    },
  };
}
