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

/** ROC-AUC, or `null` when it is undefined (no rows, or only one class present). */
export function rocAuc(y: ArrayLike<number>, prob: ArrayLike<number>): number | null {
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
  if (n === 0 || pos === 0 || neg === 0) return null;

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
  auc: number | null;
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
    return { points, auc: null };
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

export type ProfitPolicy = "call-none" | "call-all" | "threshold";

export interface ProfitCurve {
  thresholds: number[];
  profitPerCustomer: number[];
  bestThreshold: number;
  bestProfit: number;
  bestPolicyLabel: ProfitPolicy;
  /** Every exact policy that was evaluated (call-none, each distinct score, call-all). */
  evaluated: number;
}

/**
 * Exact profit-threshold search on the given sample.
 * Evaluates "call nobody" (threshold 1.01, profit 0), "call everyone" (threshold 0),
 * and one threshold at every distinct predicted probability (ties grouped, since the
 * rule is p >= threshold). The returned curve is downsampled for plotting only; the
 * optimum is always taken over every exact policy.
 */
export function profitCurve(
  y: ArrayLike<number>,
  prob: ArrayLike<number>,
  callCost: number,
  depositValue: number,
  maxPlotPoints = 240,
): ProfitCurve {
  const n = y.length;
  const none: ProfitCurve = {
    thresholds: [0, 1.01],
    profitPerCustomer: [0, 0],
    bestThreshold: 1.01,
    bestProfit: 0,
    bestPolicyLabel: "call-none",
    evaluated: 1,
  };
  if (n === 0) return none;

  const idx = new Array<number>(n);
  for (let i = 0; i < n; i++) idx[i] = i;
  idx.sort((a, b) => prob[b] - prob[a]);

  // Walk from the highest score down, adding whole tie groups, and record the
  // profit of calling everyone with score >= that distinct value.
  const exactT: number[] = [1.01];
  const exactP: number[] = [0];
  let tp = 0;
  let calls = 0;
  let i = 0;
  while (i < n) {
    const score = prob[idx[i]];
    let j = i;
    while (j < n && prob[idx[j]] === score) {
      calls++;
      if (y[idx[j]] === 1) tp++;
      j++;
    }
    exactT.push(score);
    exactP.push(depositValue * tp - callCost * calls);
    i = j;
  }
  // The last entry calls everyone (all scores >= the minimum score). Label it as call-all at 0
  // only if the minimum score is > 0; the policy itself is identical.
  const evaluated = exactT.length + 1;
  exactT.push(0);
  exactP.push(exactP[exactP.length - 1]);

  let bestK = 0; // call-none
  for (let k = 1; k < exactT.length; k++) {
    if (exactP[k] > exactP[bestK] + 1e-12) bestK = k;
  }
  const bestProfit = exactP[bestK];
  let bestThreshold = exactT[bestK];
  let bestPolicyLabel: ProfitPolicy = "threshold";
  if (bestK === 0 || bestProfit <= 0) {
    bestK = 0;
    bestThreshold = 1.01;
    bestPolicyLabel = "call-none";
  } else if (bestK === exactT.length - 1 || bestK === exactT.length - 2) {
    bestPolicyLabel = "call-all";
    bestThreshold = 0;
  }

  // Plot curve: ascending threshold order, downsampled if there are many distinct scores.
  const ascT = exactT.slice().reverse();
  const ascP = exactP.slice().reverse();
  let thresholds = ascT;
  let profits = ascP;
  if (ascT.length > maxPlotPoints) {
    thresholds = [];
    profits = [];
    for (let s = 0; s < maxPlotPoints; s++) {
      const k = Math.round((s * (ascT.length - 1)) / (maxPlotPoints - 1));
      thresholds.push(ascT[k]);
      profits.push(ascP[k]);
    }
    // Always keep the exact optimum visible on the plot.
    const bestPlotT = bestPolicyLabel === "call-none" ? 1.01 : bestThreshold;
    if (!thresholds.includes(bestPlotT)) {
      const at = thresholds.findIndex((t) => t > bestPlotT);
      const pos = at < 0 ? thresholds.length : at;
      thresholds.splice(pos, 0, bestPlotT);
      profits.splice(pos, 0, bestProfit);
    }
  }

  return {
    thresholds,
    profitPerCustomer: profits.map((p) => p / n),
    bestThreshold,
    bestProfit: bestK === 0 ? 0 : bestProfit,
    bestPolicyLabel,
    evaluated,
  };
}
