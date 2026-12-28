import type { SplitMode } from "../types";

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a += 0x6d2b79f5;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleInPlace(arr: number[], rng: () => number): void {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
}

export function makeSplit(
  y: ArrayLike<number>,
  trainRatio: number,
  mode: SplitMode,
  seed = 1,
): { trainIdx: Int32Array; testIdx: Int32Array } {
  const n = y.length;
  const nTrainTarget = Math.max(1, Math.min(n - 1, Math.round(n * trainRatio)));

  if (mode === "chronological") {
    const trainIdx = new Int32Array(nTrainTarget);
    const testIdx = new Int32Array(n - nTrainTarget);
    for (let i = 0; i < nTrainTarget; i++) trainIdx[i] = i;
    for (let i = nTrainTarget; i < n; i++) testIdx[i - nTrainTarget] = i;
    return { trainIdx, testIdx };
  }

  const pos: number[] = [];
  const neg: number[] = [];
  for (let i = 0; i < n; i++) {
    if (y[i] === 1) pos.push(i);
    else neg.push(i);
  }
  const rng = mulberry32(seed);
  shuffleInPlace(pos, rng);
  shuffleInPlace(neg, rng);

  const nPosTrain = Math.round(pos.length * trainRatio);
  const nNegTrain = nTrainTarget - nPosTrain;
  const train: number[] = [];
  const test: number[] = [];
  for (let i = 0; i < pos.length; i++) (i < nPosTrain ? train : test).push(pos[i]);
  for (let i = 0; i < neg.length; i++) (i < nNegTrain ? train : test).push(neg[i]);
  train.sort((a, b) => a - b);
  test.sort((a, b) => a - b);
  return { trainIdx: Int32Array.from(train), testIdx: Int32Array.from(test) };
}

/**
 * Build CV folds over the development rows only. When `devIdx` is given, every
 * returned index is one of those rows (original row ids), so the holdout test
 * set is never touched. Chronological folds use expanding windows over the
 * development rows sorted by row order.
 */
export function makeCvFolds(
  y: ArrayLike<number>,
  folds: number,
  mode: SplitMode,
  seed = 1,
  devIdx?: ArrayLike<number>,
): { trainIdx: Int32Array; valIdx: Int32Array }[] {
  const dev: number[] = devIdx ? Array.from(devIdx) : Array.from({ length: y.length }, (_, i) => i);
  const n = dev.length;
  const out: { trainIdx: Int32Array; valIdx: Int32Array }[] = [];

  if (mode === "chronological") {
    for (let k = 1; k <= folds; k++) {
      const trainEnd = Math.max(1, Math.floor((n * k) / (folds + 1)));
      const valEnd = Math.max(trainEnd + 1, Math.floor((n * (k + 1)) / (folds + 1)));
      const order = dev.slice().sort((a, b) => a - b);
      const trainIdx = Int32Array.from(order.slice(0, trainEnd));
      const valIdx = Int32Array.from(order.slice(trainEnd, valEnd));
      out.push({ trainIdx, valIdx });
    }
    return out;
  }

  const pos: number[] = [];
  const neg: number[] = [];
  for (const i of dev) {
    if (y[i] === 1) pos.push(i);
    else neg.push(i);
  }
  const rng = mulberry32(seed);
  shuffleInPlace(pos, rng);
  shuffleInPlace(neg, rng);

  const buckets: number[][] = Array.from({ length: folds }, () => []);
  pos.forEach((idx, i) => buckets[i % folds].push(idx));
  neg.forEach((idx, i) => buckets[i % folds].push(idx));

  for (let k = 0; k < folds; k++) {
    const val = buckets[k].slice().sort((a, b) => a - b);
    const train: number[] = [];
    for (let j = 0; j < folds; j++) {
      if (j !== k) train.push(...buckets[j]);
    }
    train.sort((a, b) => a - b);
    out.push({ trainIdx: Int32Array.from(train), valIdx: Int32Array.from(val) });
  }
  return out;
}

export function subsampleIndices(indices: Int32Array, fraction: number, seed: number): Int32Array {
  if (fraction >= 0.999) return indices;
  const n = indices.length;
  const take = Math.max(2, Math.min(n, Math.round(n * fraction)));
  const copy = Array.from(indices);
  const rng = mulberry32(seed);
  shuffleInPlace(copy, rng);
  return Int32Array.from(copy.slice(0, take).sort((a, b) => a - b));
}
