import { rocAuc } from "../metrics";

export interface CreditTable {
  features: string[];
  cols: Record<string, number[]>;
  y: number[];
  rows: number;
}

export function stratifiedSplit(y: number[], testRatio = 0.3, seed = 1): { train: number[]; test: number[] } {
  const groups = new Map<number, number[]>();
  y.forEach((label, i) => {
    const list = groups.get(label) ?? [];
    list.push(i);
    groups.set(label, list);
  });
  let state = seed >>> 0;
  const rand = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const train: number[] = [];
  const test: number[] = [];
  for (const list of groups.values()) {
    const copy = list.slice();
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    const nTest = Math.round(copy.length * testRatio);
    test.push(...copy.slice(0, nTest));
    train.push(...copy.slice(nTest));
  }
  return { train, test };
}

function matrix(table: CreditTable, idx: number[]): number[][] {
  return idx.map((row) => table.features.map((name) => table.cols[name][row]));
}

function standardize(train: number[][], rows: number[][]): number[][] {
  const d = train[0]?.length ?? 0;
  const mean = Array(d).fill(0);
  const sd = Array(d).fill(0);
  for (const row of train) for (let j = 0; j < d; j++) mean[j] += row[j];
  for (let j = 0; j < d; j++) mean[j] /= train.length || 1;
  for (const row of train) for (let j = 0; j < d; j++) sd[j] += (row[j] - mean[j]) ** 2;
  for (let j = 0; j < d; j++) sd[j] = Math.sqrt(sd[j] / (train.length || 1)) || 1;
  return rows.map((row) => row.map((v, j) => (v - mean[j]) / sd[j]));
}

export function knnProbabilities(table: CreditTable, trainIdx: number[], queryIdx: number[], k: number, scaled: boolean): number[] {
  const trainX = matrix(table, trainIdx);
  const queryX = matrix(table, queryIdx);
  const fit = scaled ? standardize(trainX, trainX) : trainX;
  const query = scaled ? standardize(trainX, queryX) : queryX;
  return query.map((q) => {
    const best: { d: number; y: number }[] = [];
    for (let i = 0; i < fit.length; i++) {
      let d = 0;
      for (let j = 0; j < q.length; j++) d += (fit[i][j] - q[j]) ** 2;
      const item = { d, y: table.y[trainIdx[i]] };
      if (best.length < k) best.push(item);
      else {
        let worst = 0;
        for (let b = 1; b < best.length; b++) if (best[b].d > best[worst].d) worst = b;
        if (item.d < best[worst].d) best[worst] = item;
      }
    }
    const votes = best.reduce((sum, item) => sum + item.y, 0);
    return votes / best.length;
  });
}

export function liveKnnAuc(table: CreditTable, sample = 2000, k = 15, scaled = true): { trainAuc: number | null; testAuc: number | null; nTrain: number; nTest: number } {
  const n = Math.min(sample, table.rows);
  const y = table.y.slice(0, n);
  const slice: CreditTable = {
    features: table.features,
    cols: Object.fromEntries(table.features.map((name) => [name, table.cols[name].slice(0, n)])),
    y,
    rows: n,
  };
  const split = stratifiedSplit(y, 0.3, 1);
  const trainProb = knnProbabilities(slice, split.train, split.train, k, scaled);
  const testProb = knnProbabilities(slice, split.train, split.test, k, scaled);
  return {
    trainAuc: rocAuc(split.train.map((i) => y[i]), trainProb),
    testAuc: rocAuc(split.test.map((i) => y[i]), testProb),
    nTrain: split.train.length,
    nTest: split.test.length,
  };
}
