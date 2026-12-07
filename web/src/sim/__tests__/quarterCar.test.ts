import { describe, expect, it } from "vitest";
import refData from "./python_ref.json";
import { buildQuarterCarParams, simulateQuarterCarRK4 } from "../quarterCar";
import { weightedRms } from "../iso2631";
import { sampleHoldInterpolated } from "../interpolation";

describe("TypeScript quarter-car twin and ISO 2631 Wk", () => {
  it("matches Python reference body RMS and Wk-weighted aw within 2%", () => {
    const params = buildQuarterCarParams(300.0, "medium");
    const sim = simulateQuarterCarRK4(refData.timeS, refData.zR, refData.zRDot, params);
    const tsBodyRms = Math.sqrt(
      sim.bodyAccMs2.reduce((acc, v) => acc + v * v, 0) / sim.bodyAccMs2.length
    );
    const tsAw = weightedRms(sim.bodyAccMs2, 1000.0);

    const bodyRelErr = Math.abs(tsBodyRms - refData.pyBodyRms) / refData.pyBodyRms;
    const awRelErr = Math.abs(tsAw - refData.pyAw) / refData.pyAw;

    console.info(
      `[TS vs Python] bodyRMS: py=${refData.pyBodyRms.toFixed(6)} ts=${tsBodyRms.toFixed(6)} err=${(bodyRelErr * 100).toFixed(4)}% | aw: py=${refData.pyAw.toFixed(6)} ts=${tsAw.toFixed(6)} err=${(awRelErr * 100).toFixed(4)}%`
    );

    expect(bodyRelErr).toBeLessThan(0.02);
    expect(awRelErr).toBeLessThan(0.02);
  });

  it("holds last valid sample across null/NaN dropouts without crashing", () => {
    const t = [0.0, 0.01, 0.02, 0.03, 0.04];
    const sig: Array<number | null> = [0.1, 0.2, null, Number.NaN, 0.5];
    expect(sampleHoldInterpolated(sig, t, 0.015)).toBe(0.2);
    expect(sampleHoldInterpolated(sig, t, 0.025)).toBe(0.2);
    expect(sampleHoldInterpolated(sig, t, 0.04)).toBe(0.5);
  });
});
