/** Replace non-finite values with training-column medians. Fit on train only. */
export function fitMedianImputer(train: number[][]): number[] {
  const d = train[0]?.length ?? 0;
  return Array.from({ length: d }, (_, j) => {
    const values = train.map((row) => row[j]).filter((value) => Number.isFinite(value)).sort((a, b) => a - b);
    if (!values.length) return 0;
    const mid = Math.floor(values.length / 2);
    return values.length % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2;
  });
}

export function applyMedianImputer(medians: number[], rows: number[][]): number[][] {
  return rows.map((row) => row.map((value, j) => (Number.isFinite(value) ? value : medians[j])));
}

export function hasNonFinite(rows: number[][]): boolean {
  return rows.some((row) => row.some((value) => !Number.isFinite(value)));
}
