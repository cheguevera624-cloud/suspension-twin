export type RoadClass = "A" | "B" | "C" | "D" | "E";
export type DampingSetting = "soft" | "medium" | "firm";

export const SIM_CONFIG = {
  seed: 42,
  sampleRateHz: 1000,
  durationS: 5.0,
  road: {
    n0: 0.1,
    w: 2.0,
    nMin: 0.01,
    nMax: 10.0,
    numFrequencies: 500,
    classes: {
      A: 1.6e-5,
      B: 6.4e-5,
      C: 2.56e-4,
      D: 1.024e-3,
      E: 4.096e-3,
    } as Record<RoadClass, number>,
  },
  vehicle: {
    sprungMassNominalKg: 300.0,
    sprungMassMinKg: 250.0,
    sprungMassMaxKg: 400.0,
    unsprungMassKg: 40.0,
    suspensionStiffnessNm: 22000.0,
    tireStiffnessNm: 200000.0,
    tireDampingNsm: 100.0,
    dampingSettings: {
      soft: 1000.0,
      medium: 1800.0,
      firm: 2800.0,
    } as Record<DampingSetting, number>,
  },
  comfortThresholds: {
    notUncomfortableMax: 0.315,
    aLittleUncomfortableMax: 0.63,
    fairlyUncomfortableMax: 1.0,
    uncomfortableMax: 1.6,
    veryUncomfortableMax: 2.5,
  },
};
