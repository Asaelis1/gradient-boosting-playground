import type { DecisionPolicy, RocPoint } from "../types";

export function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

export function logLoss(y: ArrayLike<number>, p: ArrayLike<number>): number {
  const n = y.length;
  if (n === 0) return 0;
  let sum = 0;
  const eps = 1e-12;
  for (let i = 0; i < n; i++) {
    const pi = Math.min(1 - eps, Math.max(eps, p[i]));
    sum -= y[i] === 1 ? Math.log(pi) : Math.log(1 - pi);
  }
  return sum / n;
}

/**
 * ROC-AUC with exact average-rank tie handling (Mann-Whitney U).
 * Returns null when only one class is present (AUC is mathematically undefined).
 */
export function rocAuc(y: ArrayLike<number>, score: ArrayLike<number>): number | null {
  const n = y.length;
  if (n === 0) return null;
  const order = new Int32Array(n);
  let pos = 0;
  for (let i = 0; i < n; i++) {
    order[i] = i;
    if (y[i] === 1) pos++;
  }
  const neg = n - pos;
  if (pos === 0 || neg === 0) return null;

  order.sort((a, b) => score[a] - score[b]);

  let rankSum = 0;
  let i = 0;
  while (i < n) {
    let j = i + 1;
    const s = score[order[i]];
    while (j < n && score[order[j]] === s) j++;
    const avgRank = (i + 1 + j) / 2;
    let posInTie = 0;
    for (let k = i; k < j; k++) {
      if (y[order[k]] === 1) posInTie++;
    }
    rankSum += posInTie * avgRank;
    i = j;
  }
  return (rankSum - (pos * (pos + 1)) / 2) / (pos * neg);
}

/** Exact policy decision — never rounds or clamps the threshold. */
export function policyCalls(policy: DecisionPolicy, prob: number): boolean {
  if (policy.kind === "call-none") return false;
  if (policy.kind === "call-all") return true;
  return prob >= policy.value;
}

/** Format a policy for display; rounds ONLY display text. */
export function policyLabel(policy: DecisionPolicy, decimals = 3): string {
  if (policy.kind === "call-none") return "Call none";
  if (policy.kind === "call-all") return "Call all";
  return `p ≥ ${policy.value.toFixed(decimals)}`;
}

export function policyEquals(a: DecisionPolicy, b: DecisionPolicy): boolean {
  if (a.kind !== b.kind) return false;
  if (a.kind === "threshold" && b.kind === "threshold") return a.value === b.value;
  return true;
}

export interface PolicyEvaluation {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  called: number;
  total: number;
  profit: number;
  precision: number;
  recall: number;
  fpr: number;
  tpr: number;
}

/** Evaluate an explicit DecisionPolicy at full IEEE-754 precision. */
export function evaluatePolicy(
  y: ArrayLike<number>,
  prob: ArrayLike<number>,
  policy: DecisionPolicy,
  cost: number,
  value: number,
): PolicyEvaluation {
  const n = y.length;
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (let i = 0; i < n; i++) {
    const pred = policyCalls(policy, prob[i]);
    if (pred) {
      if (y[i] === 1) tp++;
      else fp++;
    } else {
      if (y[i] === 1) fn++;
      else tn++;
    }
  }
  const called = tp + fp;
  const pos = tp + fn;
  const neg = tn + fp;
  const profit = tp * value - called * cost;
  return {
    tp,
    fp,
    tn,
    fn,
    called,
    total: n,
    profit,
    precision: called > 0 ? tp / called : 0,
    recall: pos > 0 ? tp / pos : 0,
    fpr: neg > 0 ? fp / neg : 0,
    tpr: pos > 0 ? tp / pos : 0,
  };
}

/** Exact ROC operating point for any explicit DecisionPolicy. */
export function operatingPointForPolicy(
  y: ArrayLike<number>,
  prob: ArrayLike<number>,
  policy: DecisionPolicy,
): { fpr: number; tpr: number } {
  const ev = evaluatePolicy(y, prob, policy, 0, 0);
  return { fpr: ev.fpr, tpr: ev.tpr };
}

/** Downsampled ROC curve (up to maxPoints points) for fast SVG rendering. */
export function rocCurve(y: ArrayLike<number>, prob: ArrayLike<number>, maxPoints = 90): RocPoint[] {
  const n = y.length;
  if (n === 0) return [];
  let pos = 0;
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    order[i] = i;
    if (y[i] === 1) pos++;
  }
  const neg = n - pos;
  if (pos === 0 || neg === 0) {
    return [
      { fpr: 0, tpr: 0, threshold: 1 },
      { fpr: 1, tpr: 1, threshold: 0 },
    ];
  }
  order.sort((a, b) => prob[b] - prob[a]);

  const raw: RocPoint[] = [{ fpr: 0, tpr: 0, threshold: 1 }];
  let tp = 0;
  let fp = 0;
  let i = 0;
  while (i < n) {
    const s = prob[order[i]];
    while (i < n && prob[order[i]] === s) {
      if (y[order[i]] === 1) tp++;
      else fp++;
      i++;
    }
    raw.push({ fpr: fp / neg, tpr: tp / pos, threshold: s });
  }
  if (raw.length <= maxPoints) return raw;
  const out: RocPoint[] = [];
  for (let k = 0; k < maxPoints; k++) {
    const idx = Math.round((k * (raw.length - 1)) / (maxPoints - 1));
    out.push(raw[idx]);
  }
  return out;
}

export function operatingPoint(
  y: ArrayLike<number>,
  prob: ArrayLike<number>,
  threshold: number,
): { fpr: number; tpr: number } {
  return operatingPointForPolicy(y, prob, { kind: "threshold", value: threshold });
}

export interface ThresholdStats {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  called: number;
  precision: number;
  recall: number;
  profit: number;
}

export function thresholdMetrics(
  y: ArrayLike<number>,
  prob: ArrayLike<number>,
  threshold: number,
  cost: number,
  value: number,
): ThresholdStats {
  const ev = evaluatePolicy(y, prob, { kind: "threshold", value: threshold }, cost, value);
  return {
    tp: ev.tp,
    fp: ev.fp,
    tn: ev.tn,
    fn: ev.fn,
    called: ev.called,
    precision: ev.precision,
    recall: ev.recall,
    profit: ev.profit,
  };
}

export interface ProfitCurveResult {
  points: { threshold: number; profit: number; called: number }[];
  /** Exact full-precision optimal policy: call-none, call-all, or threshold(exactScore). */
  bestPolicy: DecisionPolicy;
  bestProfit: number;
  /** Back-compat numeric representation for plotting only. */
  bestThreshold: number;
  bestMode: "none" | "all" | "threshold";
  breakEvenPolicy: DecisionPolicy;
  breakEvenThreshold: number;
  breakEvenProfit: number;
  callAllProfit: number;
  callNoneProfit: number;
}

/**
 * Exact expected profit curve over every distinct predicted score plus explicit
 * call-none and call-all policies. Never clamps or rounds the optimal threshold.
 */
export function profitCurve(
  y: ArrayLike<number>,
  prob: ArrayLike<number>,
  cost: number,
  value: number,
): ProfitCurveResult {
  const n = y.length;
  const breakEvenThreshold = value > 0 ? cost / value : 1;
  const breakEvenPolicy: DecisionPolicy =
    breakEvenThreshold > 1
      ? { kind: "call-none" }
      : breakEvenThreshold <= 0
        ? { kind: "call-all" }
        : { kind: "threshold", value: breakEvenThreshold };

  const breakEvenProfit = evaluatePolicy(y, prob, breakEvenPolicy, cost, value).profit;
  const callNoneProfit = 0;

  let totalPos = 0;
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    order[i] = i;
    if (y[i] === 1) totalPos++;
  }
  const callAllProfit = totalPos * value - n * cost;

  if (n === 0) {
    return {
      points: [],
      bestPolicy: { kind: "call-none" },
      bestProfit: 0,
      bestThreshold: 1,
      bestMode: "none",
      breakEvenPolicy,
      breakEvenThreshold,
      breakEvenProfit: 0,
      callAllProfit: 0,
      callNoneProfit: 0,
    };
  }

  // Sort descending by probability so prefix sums give exact (called, tp) for each distinct score
  order.sort((a, b) => prob[b] - prob[a]);

  let bestPolicy: DecisionPolicy = { kind: "call-none" };
  let bestProfit = callNoneProfit;
  let bestThreshold = 1;

  if (callAllProfit > bestProfit) {
    bestProfit = callAllProfit;
    bestPolicy = { kind: "call-all" };
    bestThreshold = 0;
  }

  let tp = 0;
  let called = 0;
  let i = 0;
  while (i < n) {
    const score = prob[order[i]];
    while (i < n && prob[order[i]] === score) {
      called++;
      if (y[order[i]] === 1) tp++;
      i++;
    }
    const profit = tp * value - called * cost;
    if (profit > bestProfit) {
      bestProfit = profit;
      if (called === n) {
        bestPolicy = { kind: "call-all" };
        bestThreshold = 0;
      } else {
        bestPolicy = { kind: "threshold", value: score };
        bestThreshold = score;
      }
    }
  }

  // Sampled points for plotting on [0, 1]
  const points: { threshold: number; profit: number; called: number }[] = [];
  for (let k = 0; k <= 100; k++) {
    const t = k / 100;
    const ev = evaluatePolicy(y, prob, { kind: "threshold", value: t }, cost, value);
    points.push({ threshold: t, profit: ev.profit, called: ev.called });
  }

  return {
    points,
    bestPolicy,
    bestProfit,
    bestThreshold,
    bestMode: bestPolicy.kind === "call-none" ? "none" : bestPolicy.kind === "call-all" ? "all" : "threshold",
    breakEvenPolicy,
    breakEvenThreshold,
    breakEvenProfit,
    callAllProfit,
    callNoneProfit,
  };
}

export function clipProb(p: number, eps = 1e-6): number {
  return Math.min(1 - eps, Math.max(eps, p));
}

export function logit(p: number): number {
  const c = clipProb(p);
  return Math.log(c / (1 - c));
}

export interface PrPoint {
  recall: number;
  precision: number;
  threshold: number;
}

export interface CalibrationBin {
  lo: number;
  hi: number;
  meanPred: number;
  observed: number;
  count: number;
}

/** Precision–recall curve, high score to low. Empty when a class is missing. */
export function prCurve(y: ArrayLike<number>, prob: ArrayLike<number>, maxPoints = 90): PrPoint[] {
  const n = y.length;
  if (n === 0) return [];
  let pos = 0;
  for (let i = 0; i < n; i++) if (y[i] === 1) pos++;
  if (pos === 0 || pos === n) return [];
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => prob[b] - prob[a]);
  const points: PrPoint[] = [{ recall: 0, precision: 1, threshold: 1 }];
  let tp = 0;
  let fp = 0;
  for (let k = 0; k < n; k++) {
    const i = order[k];
    if (y[i] === 1) tp++;
    else fp++;
    const recall = tp / pos;
    const precision = tp / (tp + fp);
    points.push({ recall, precision, threshold: prob[i] });
  }
  if (points.length <= maxPoints) return points;
  const step = (points.length - 1) / (maxPoints - 1);
  const sampled: PrPoint[] = [];
  for (let i = 0; i < maxPoints; i++) sampled.push(points[Math.round(i * step)]);
  return sampled;
}

/** Average precision: sum of precision at each positive, divided by the positive count. */
export function averagePrecision(y: ArrayLike<number>, prob: ArrayLike<number>): number | null {
  const n = y.length;
  if (n === 0) return null;
  let pos = 0;
  for (let i = 0; i < n; i++) if (y[i] === 1) pos++;
  if (pos === 0) return null;
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => prob[b] - prob[a]);
  let tp = 0;
  let seen = 0;
  let sum = 0;
  for (const i of order) {
    seen++;
    if (y[i] === 1) {
      tp++;
      sum += tp / seen;
    }
  }
  return sum / pos;
}

export function brierScore(y: ArrayLike<number>, prob: ArrayLike<number>): number | null {
  const n = y.length;
  if (n === 0) return null;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const d = prob[i] - y[i];
    sum += d * d;
  }
  return sum / n;
}

export function calibrationBins(y: ArrayLike<number>, prob: ArrayLike<number>, bins = 10): CalibrationBin[] {
  const out: CalibrationBin[] = [];
  for (let b = 0; b < bins; b++) {
    const lo = b / bins;
    const hi = (b + 1) / bins;
    let count = 0;
    let pred = 0;
    let obs = 0;
    for (let i = 0; i < y.length; i++) {
      const p = prob[i];
      const inBin = b === bins - 1 ? p >= lo && p <= hi : p >= lo && p < hi;
      if (!inBin) continue;
      count++;
      pred += p;
      obs += y[i];
    }
    out.push({
      lo,
      hi,
      meanPred: count ? pred / count : (lo + hi) / 2,
      observed: count ? obs / count : 0,
      count,
    });
  }
  return out;
}

export function r2Score(yTrue: ArrayLike<number>, yPred: ArrayLike<number>): number {
  const n = yTrue.length;
  if (n === 0) return 0;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += yTrue[i];
  mean /= n;
  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < n; i++) {
    const r = yTrue[i] - yPred[i];
    const t = yTrue[i] - mean;
    ssRes += r * r;
    ssTot += t * t;
  }
  return ssTot > 1e-12 ? 1 - ssRes / ssTot : 0;
}
