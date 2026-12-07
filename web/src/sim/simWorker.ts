import { SIM_CONFIG, type DampingSetting, type RoadClass } from "./config.ts";
import { generateIso8608Profile, injectRoadEvent, type RoadEventType } from "./road.ts";
import { buildQuarterCarParams, simulateQuarterCarRK4 } from "./quarterCar.ts";
import { buildHalfCarParams, simulateHalfCarRK4 } from "./halfCar.ts";
import { comfortClass, slidingWindowWeightedRms, weightedRms } from "./iso2631.ts";

export interface WorkerRequest {
  requestId: number;
  roadClass: RoadClass;
  speedKmh: number;
  sprungMassKg: number;
  dampingSetting: DampingSetting;
  eventType: RoadEventType;
  modelType: "quarter" | "half";
  nonlinear: boolean;
  skyhook: boolean;
}

self.onmessage = (e: MessageEvent<WorkerRequest>) => {
  const {
    requestId,
    roadClass,
    speedKmh,
    sprungMassKg,
    dampingSetting,
    eventType,
    modelType,
    nonlinear,
    skyhook,
  } = e.data;

  const baseRoad = generateIso8608Profile(
    roadClass,
    speedKmh,
    SIM_CONFIG.durationS,
    SIM_CONFIG.sampleRateHz,
    SIM_CONFIG.seed
  );
  const road = injectRoadEvent(baseRoad, eventType, 2.0);

  const step = 10;
  let aw = 0;
  let timeS: Float64Array;
  let bodyAcc: Float64Array;
  let suspTravel: Float64Array;
  let zS: Float64Array;
  let zUf: Float64Array;
  let zUr: Float64Array | null = null;
  let thetaRad: Float64Array | null = null;
  let roadElev: Float64Array;

  if (modelType === "half") {
    const params = buildHalfCarParams(sprungMassKg, dampingSetting, nonlinear, skyhook);
    const sim = simulateHalfCarRK4(road.timeS, road.zR, road.zRDot, speedKmh, params);
    aw = weightedRms(sim.bodyAccMs2, SIM_CONFIG.sampleRateHz);
    timeS = sim.timeS;
    bodyAcc = sim.bodyAccMs2;
    suspTravel = sim.frontSuspTravelM;
    zS = sim.zS;
    zUf = sim.zUf;
    zUr = sim.zUr;
    thetaRad = sim.thetaRad;
    roadElev = sim.roadElevationM;
  } else {
    const params = buildQuarterCarParams(sprungMassKg, dampingSetting);
    const sim = simulateQuarterCarRK4(road.timeS, road.zR, road.zRDot, params);
    aw = weightedRms(sim.bodyAccMs2, SIM_CONFIG.sampleRateHz);
    timeS = sim.timeS;
    bodyAcc = sim.bodyAccMs2;
    suspTravel = sim.suspensionTravelM;
    zS = sim.zS;
    zUf = sim.zU;
    roadElev = sim.roadElevationM;
  }

  const slidingAw = slidingWindowWeightedRms(bodyAcc, SIM_CONFIG.sampleRateHz, 2.0);
  const nOut = Math.floor(timeS.length / step);
  const time_s = new Array<number>(nOut);
  const fused_body_acc = new Array<number>(nOut);
  const fused_suspension_travel = new Array<number>(nOut);
  const fused_body_disp = new Array<number>(nOut);
  const fused_wheel_disp = new Array<number>(nOut);
  const fused_rear_wheel_disp = zUr ? new Array<number>(nOut) : undefined;
  const fused_pitch_rad = thetaRad ? new Array<number>(nOut) : undefined;
  const fused_roll_rad = new Array<number>(nOut);
  const fused_road_elevation = new Array<number>(nOut);
  const fused_aw = new Array<number>(nOut);

  for (let i = 0; i < nOut; i++) {
    const k = i * step;
    time_s[i] = timeS[k];
    fused_body_acc[i] = bodyAcc[k];
    fused_suspension_travel[i] = suspTravel[k];
    fused_body_disp[i] = zS[k];
    fused_wheel_disp[i] = zUf[k];
    if (fused_rear_wheel_disp && zUr) fused_rear_wheel_disp[i] = zUr[k];
    if (fused_pitch_rad && thetaRad) fused_pitch_rad[i] = thetaRad[k];
    // Left/right road cross-slope offset induces subtle roll
    const kPrev = Math.max(0, k - 35);
    fused_roll_rad[i] = (roadElev[k] - roadElev[kPrev]) * 0.45;
    fused_road_elevation[i] = roadElev[k];
    fused_aw[i] = slidingAw[k];
  }

  self.postMessage({
    requestId,
    aw,
    isoClass: comfortClass(aw),
    playback: {
      time_s,
      fused_body_acc,
      fused_suspension_travel,
      fused_body_disp,
      fused_wheel_disp,
      fused_rear_wheel_disp,
      fused_pitch_rad,
      fused_roll_rad,
      fused_road_elevation,
      fused_aw,
    },
  });
};
