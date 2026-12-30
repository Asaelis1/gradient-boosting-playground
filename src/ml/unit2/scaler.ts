export interface StandardScalerState {
  mean: number[];
  scale: number[];
  n: number;
  variance: "population";
}

/** Population StandardScaler. Fit on training rows only. Zero variance uses scale 1. */
export function fitStandardScaler(train: number[][]): StandardScalerState {
  const d = train[0]?.length ?? 0;
  const n = train.length;
  const mean = Array(d).fill(0);
  for (const row of train) for (let j = 0; j < d; j++) mean[j] += row[j];
  for (let j = 0; j < d; j++) mean[j] /= n || 1;
  const scale = Array(d).fill(1);
  for (let j = 0; j < d; j++) {
    let sum = 0;
    for (const row of train) sum += (row[j] - mean[j]) ** 2;
    const variance = n ? sum / n : 0;
    scale[j] = variance > 0 ? Math.sqrt(variance) : 1;
  }
  return { mean, scale, n, variance: "population" };
}

export function transformStandard(state: StandardScalerState, rows: number[][]): number[][] {
  return rows.map((row) => row.map((value, j) => (value - state.mean[j]) / state.scale[j]));
}
