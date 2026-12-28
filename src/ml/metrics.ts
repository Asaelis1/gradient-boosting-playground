export function sigmoid(z: number): number {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

export function clipProb(p: number): number {
  return Math.min(1 - 1e-15, Math.max(1e-15, p));
}

export function logit(p: number): number {
  const c = clipProb(p);
  return Math.log(c / (1 - c));
}

export function logLoss(y: ArrayLike<number>, prob: ArrayLike<number>): number {
  const n = y.length;
  if (n === 0) return 0;
  let s = 0;
  for (let i = 0; i < n; i++) {
    const p = clipProb(prob[i]);
    s += y[i] === 1 ? -Math.log(p) : -Math.log(1 - p);
  }
  return s / n;
}

export function rocAuc(y: ArrayLike<number>, prob: ArrayLike<number>): number {
  const n = y.length;
  const idx = new Array<number>(n);
  for (let i = 0; i < n; i++) idx[i] = i;
  idx.sort((a, b) => prob[a] - prob[b]);

  let pos = 0;
  let neg = 0;
  for (let i = 0; i < n; i++) {
    if (y[i] === 1) pos++;
    else neg++;
  }
  if (pos === 0 || neg === 0) return 0.5;

  // Mann–Whitney with average ranks for ties.
  let rankSumPos = 0;
  let i = 0;
  while (i < n) {
    let j = i + 1;
    while (j < n && prob[idx[j]] === prob[idx[i]]) j++;
    const avgRank = (i + 1 + j) / 2;
    for (let k = i; k < j; k++) {
      if (y[idx[k]] === 1) rankSumPos += avgRank;
    }
    i = j;
  }
  return (rankSumPos - (pos * (pos + 1)) / 2) / (pos * neg);
}

export interface ThresholdMetrics {
  precision: number;
  recall: number;
  f1: number;
  calls: number;
  wins: number;
  profit: number;
  profitPerCustomer: number;
  /** Called and subscribed. */
  tp: number;
  /** Called but did not subscribe. */
  fp: number;
  /** Skipped and did not subscribe. */
  tn: number;
  /** Skipped but would have subscribed. */
  fn: number;
  /** FP / (FP + TN). */
  fpr: number;
  /** TN / (FP + TN) = 1 − FPR. */
  specificity: number;
  /** (TP + TN) / n. */
  accuracy: number;
}

export function thresholdMetrics(
  y: ArrayLike<number>,
  prob: ArrayLike<number>,
  threshold: number,
  callCost: number,
  depositValue: number,
): ThresholdMetrics {
  const n = y.length;
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  let calls = 0;
  for (let i = 0; i < n; i++) {
    const call = prob[i] >= threshold;
    if (call) {
      calls++;
      if (y[i] === 1) tp++;
      else fp++;
    } else if (y[i] === 1) {
      fn++;
    } else {
      tn++;
    }
  }
  const precision = calls === 0 ? 0 : tp / calls;
  const recall = tp + fn === 0 ? 0 : tp / (tp + fn);
  const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);
  const negatives = fp + tn;
  const fpr = negatives === 0 ? 0 : fp / negatives;
  const specificity = negatives === 0 ? 0 : tn / negatives;
  const accuracy = n === 0 ? 0 : (tp + tn) / n;
  const profit = depositValue * tp - callCost * calls;
  return {
    precision,
    recall,
    f1,
    calls,
    wins: tp,
    profit,
    profitPerCustomer: n === 0 ? 0 : profit / n,
    tp,
    fp,
    tn,
    fn,
    fpr,
    specificity,
    accuracy,
  };
}

export interface RocCurve {
  points: { fpr: number; tpr: number; threshold: number }[];
  auc: number;
}

export function rocCurve(y: ArrayLike<number>, prob: ArrayLike<number>): RocCurve {
  const n = y.length;
  const idx = new Array<number>(n);
  for (let i = 0; i < n; i++) idx[i] = i;
  idx.sort((a, b) => prob[b] - prob[a]);

  let pos = 0;
  let neg = 0;
  for (let i = 0; i < n; i++) {
    if (y[i] === 1) pos++;
    else neg++;
  }
  const points = [{ fpr: 0, tpr: 0, threshold: 1.01 }];
  if (pos === 0 || neg === 0) {
    points.push({ fpr: 1, tpr: 1, threshold: -0.01 });
    return { points, auc: 0.5 };
  }

  let tp = 0;
  let fp = 0;
  let i = 0;
  while (i < n) {
    const score = prob[idx[i]];
    let j = i;
    while (j < n && prob[idx[j]] === score) {
      if (y[idx[j]] === 1) tp++;
      else fp++;
      j++;
    }
    points.push({ fpr: fp / neg, tpr: tp / pos, threshold: score });
    i = j;
  }
  if (points[points.length - 1].fpr !== 1 || points[points.length - 1].tpr !== 1) {
    points.push({ fpr: 1, tpr: 1, threshold: -0.01 });
  }
  return { points, auc: rocAuc(y, prob) };
}

export function operatingPoint(
  y: ArrayLike<number>,
  prob: ArrayLike<number>,
  threshold: number,
): { fpr: number; tpr: number } {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (let i = 0; i < y.length; i++) {
    const call = prob[i] >= threshold;
    if (y[i] === 1) {
      if (call) tp++;
      else fn++;
    } else if (call) fp++;
    else tn++;
  }
  return {
    fpr: fp + tn === 0 ? 0 : fp / (fp + tn),
    tpr: tp + fn === 0 ? 0 : tp / (tp + fn),
  };
}

export function r2Score(actual: ArrayLike<number>, predicted: ArrayLike<number>): number {
  const n = actual.length;
  if (n === 0) return 0;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += actual[i];
  mean /= n;
  let ssTot = 0;
  let ssRes = 0;
  for (let i = 0; i < n; i++) {
    const d = actual[i] - mean;
    ssTot += d * d;
    const e = actual[i] - predicted[i];
    ssRes += e * e;
  }
  if (ssTot < 1e-18) return ssRes < 1e-18 ? 1 : 0;
  return 1 - ssRes / ssTot;
}

export function profitCurve(
  y: ArrayLike<number>,
  prob: ArrayLike<number>,
  callCost: number,
  depositValue: number,
  steps = 79,
): { thresholds: number[]; profitPerCustomer: number[]; bestThreshold: number; bestProfit: number } {
  const thresholds: number[] = [];
  const profitPerCustomer: number[] = [];
  let bestThreshold = 0.5;
  let bestProfit = -Infinity;
  for (let s = 0; s < steps; s++) {
    const t = 0.02 + (0.78 * s) / (steps - 1);
    const m = thresholdMetrics(y, prob, t, callCost, depositValue);
    thresholds.push(t);
    profitPerCustomer.push(m.profitPerCustomer);
    if (m.profit > bestProfit) {
      bestProfit = m.profit;
      bestThreshold = t;
    }
  }
  return { thresholds, profitPerCustomer, bestThreshold, bestProfit };
}
