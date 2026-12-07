export interface VehicleState {
  heave: number;
  pitch: number;
  roll: number;
  wheelHop: [number, number, number, number];
  springLength: [number, number, number, number];
  damperVelocity: [number, number, number, number];
  vehicleSpeed: number;
  aw: number;
  supported: boolean;
  sigma?: number;
  isDropout?: boolean;
  isAnomaly?: boolean;
}
