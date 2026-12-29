import type { BaselineResult, EncodedTable, Hyperparams } from "../types";
import { logLoss, rocAuc, sigmoid } from "./metrics";

/**
 * L2-regularized binary logistic regression baseline.
 * Standardization (mean / std) and missing-value mean fallback are fitted on trainIdx ONLY.
 */
export function fitLogisticRegression(
  table: EncodedTable,
  trainIdx: Int32Array,
  testIdx: Int32Array,
  l2 = 1.0,
): BaselineResult {
  const nTrain = trainIdx.length;
  const nTest = testIdx.length;
  const d = table.features.length;

  // Fit mean & std on trainIdx only
  const mean = new Float64Array(d);
  const std = new Float64Array(d);
  for (let f = 0; f < d; f++) {
    const col = table.columns[f];
    let sum = 0;
    let cnt = 0;
    for (let k = 0; k < nTrain; k++) {
      const v = col[trainIdx[k]];
      if (Number.isFinite(v)) {
        sum += v;
        cnt++;
      }
    }
    const m = cnt > 0 ? sum / cnt : 0;
    mean[f] = m;
    let sq = 0;
    for (let k = 0; k < nTrain; k++) {
      const v = col[trainIdx[k]];
      if (Number.isFinite(v)) {
        const diff = v - m;
        sq += diff * diff;
      }
    }
    const s = cnt > 1 ? Math.sqrt(sq / cnt) : 1;
    std[f] = s > 1e-9 ? s : 1;
  }

  // Build standardized train matrix (row-major for cache locality)
  const X = new Float64Array(nTrain * d);
  const yTrain = new Uint8Array(nTrain);
  let posTrain = 0;
  for (let k = 0; k < nTrain; k++) {
    const rowIdx = trainIdx[k];
    yTrain[k] = table.y[rowIdx];
    if (yTrain[k] === 1) posTrain++;
    const base = k * d;
    for (let f = 0; f < d; f++) {
      const v = table.columns[f][rowIdx];
      X[base + f] = Number.isFinite(v) ? (v - mean[f]) / std[f] : 0;
    }
  }

  // Diagonal-preconditioned Newton / gradient descent with momentum
  const w = new Float64Array(d);
  const p0 = Math.min(1 - 1e-6, Math.max(1e-6, posTrain / Math.max(1, nTrain)));
  let bias = Math.log(p0 / (1 - p0));

  const grad = new Float64Array(d);
  const hess = new Float64Array(d);
  const wCand = new Float64Array(d);
  const maxIter = 100;
  const regScale = l2 / Math.max(1, nTrain);
  const invN = 1 / Math.max(1, nTrain);

  const evalObj = (weights: Float64Array, b: number): number => {
    let loss = 0;
    for (let k = 0; k < nTrain; k++) {
      const base = k * d;
      let z = b;
      for (let f = 0; f < d; f++) z += weights[f] * X[base + f];
      const zc = Math.max(-20, Math.min(20, z));
      const p = sigmoid(zc);
      loss -= yTrain[k] === 1 ? Math.log(Math.max(1e-12, p)) : Math.log(Math.max(1e-12, 1 - p));
    }
    let reg = 0;
    for (let f = 0; f < d; f++) reg += weights[f] * weights[f];
    return loss * invN + 0.5 * regScale * reg;
  };

  let curObj = evalObj(w, bias);

  for (let iter = 0; iter < maxIter; iter++) {
    grad.fill(0);
    hess.fill(0);
    let gBias = 0;
    let hBias = 0;

    for (let k = 0; k < nTrain; k++) {
      const base = k * d;
      let z = bias;
      for (let f = 0; f < d; f++) z += w[f] * X[base + f];
      const p = sigmoid(Math.max(-20, Math.min(20, z)));
      const err = p - yTrain[k];
      const h = Math.max(1e-6, p * (1 - p));
      gBias += err;
      hBias += h;
      for (let f = 0; f < d; f++) {
        const xv = X[base + f];
        if (xv !== 0) {
          grad[f] += err * xv;
          hess[f] += h * xv * xv;
        }
      }
    }

    const dirBias = (gBias * invN) / (hBias * invN + 1e-3);
    const dir = new Float64Array(d);
    let maxDir = Math.abs(dirBias);
    for (let f = 0; f < d; f++) {
      const gf = grad[f] * invN + regScale * w[f];
      const hf = hess[f] * invN + regScale + 1e-2;
      dir[f] = gf / hf;
      if (Math.abs(dir[f]) > maxDir) maxDir = Math.abs(dir[f]);
    }
    if (maxDir < 1e-5) break;

    // Backtracking line search guarantees monotonic decrease of L2-regularized log-loss
    let alpha = 0.5;
    let accepted = false;
    for (let ls = 0; ls < 8; ls++) {
      const bCand = bias - alpha * dirBias;
      for (let f = 0; f < d; f++) wCand[f] = w[f] - alpha * dir[f];
      const candObj = evalObj(wCand, bCand);
      if (candObj <= curObj) {
        bias = bCand;
        w.set(wCand);
        curObj = candObj;
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) break;
  }

  const trainProb = new Float64Array(nTrain);
  for (let k = 0; k < nTrain; k++) {
    const base = k * d;
    let z = bias;
    for (let f = 0; f < d; f++) z += w[f] * X[base + f];
    trainProb[k] = sigmoid(z);
  }

  const testProb = new Float64Array(nTest);
  const yTest = new Uint8Array(nTest);
  for (let k = 0; k < nTest; k++) {
    const rowIdx = testIdx[k];
    yTest[k] = table.y[rowIdx];
    let z = bias;
    for (let f = 0; f < d; f++) {
      const v = table.columns[f][rowIdx];
      const xv = Number.isFinite(v) ? (v - mean[f]) / std[f] : 0;
      z += w[f] * xv;
    }
    testProb[k] = sigmoid(z);
  }

  return {
    name: "Logistic Regression (L2)",
    kind: "logistic",
    trainAuc: rocAuc(yTrain, trainProb),
    testAuc: rocAuc(yTest, testProb),
    trainLoss: logLoss(yTrain, trainProb),
    testLoss: logLoss(yTest, testProb),
    testProb: Array.from(testProb),
    note: "Standardized on training fold only (L2 = 1.0); linear in log-odds.",
  };
}

interface CartNode {
  leaf: boolean;
  prob: number;
  feature?: number;
  threshold?: number;
  missingLeft?: boolean;
  left?: CartNode;
  right?: CartNode;
}

function giniImpurity(pos: number, n: number): number {
  if (n <= 0) return 0;
  const p = pos / n;
  return 2 * p * (1 - p);
}

/**
 * Single CART Decision Tree baseline (Gini impurity, native missing-value routing,
 * Laplace-smoothed leaf probabilities, same maxDepth / minSamplesLeaf as GBDT).
 */
export function fitSingleDecisionTree(
  table: EncodedTable,
  trainIdx: Int32Array,
  testIdx: Int32Array,
  hyper: Pick<Hyperparams, "maxDepth" | "minSamplesLeaf" | "maxLeafNodes">,
): BaselineResult {
  const d = table.features.length;
  const minLeaf = Math.max(1, hyper.minSamplesLeaf);
  const maxDepth = Math.max(1, hyper.maxDepth);

  function build(indices: number[], depth: number): CartNode {
    const n = indices.length;
    let pos = 0;
    for (const idx of indices) if (table.y[idx] === 1) pos++;
    const prob = (pos + 1) / (n + 2);
    if (depth >= maxDepth || n < 2 * minLeaf || pos === 0 || pos === n) {
      return { leaf: true, prob };
    }

    const parentGini = giniImpurity(pos, n);
    let bestGain = 1e-7;
    let bestF = -1;
    let bestThr = 0;
    let bestMissingLeft = true;

    for (let f = 0; f < d; f++) {
      const col = table.columns[f];
      const obs: { v: number; y: number }[] = [];
      let missN = 0;
      let missPos = 0;
      for (const idx of indices) {
        const v = col[idx];
        if (Number.isFinite(v)) {
          obs.push({ v, y: table.y[idx] });
        } else {
          missN++;
          if (table.y[idx] === 1) missPos++;
        }
      }
      if (obs.length === 0) continue;
      obs.sort((a, b) => a.v - b.v);

      // Evaluate up to 48 quantile thresholds for speed on large N
      const step = Math.max(1, Math.floor(obs.length / 48));
      let leftObsN = 0;
      let leftObsPos = 0;
      const totalObsN = obs.length;

      for (let i = 0; i < totalObsN - 1; i++) {
        leftObsN++;
        leftObsPos += obs[i].y;
        if (obs[i].v === obs[i + 1].v) continue;
        if (i % step !== 0 && i !== totalObsN - 2) continue;

        const thr = 0.5 * (obs[i].v + obs[i + 1].v);
        for (const mLeft of missN > 0 ? [true, false] : [true]) {
          const lN = leftObsN + (mLeft ? missN : 0);
          const lPos = leftObsPos + (mLeft ? missPos : 0);
          const rN = n - lN;
          const rPos = pos - lPos;
          if (lN < minLeaf || rN < minLeaf) continue;
          const gain = parentGini - (lN / n) * giniImpurity(lPos, lN) - (rN / n) * giniImpurity(rPos, rN);
          if (gain > bestGain) {
            bestGain = gain;
            bestF = f;
            bestThr = thr;
            bestMissingLeft = mLeft;
          }
        }
      }
    }

    if (bestF === -1) return { leaf: true, prob };

    const leftIdx: number[] = [];
    const rightIdx: number[] = [];
    const col = table.columns[bestF];
    for (const idx of indices) {
      const v = col[idx];
      const goLeft = !Number.isFinite(v) ? bestMissingLeft : v <= bestThr;
      if (goLeft) leftIdx.push(idx);
      else rightIdx.push(idx);
    }
    if (leftIdx.length < minLeaf || rightIdx.length < minLeaf) {
      return { leaf: true, prob };
    }
    return {
      leaf: false,
      prob,
      feature: bestF,
      threshold: bestThr,
      missingLeft: bestMissingLeft,
      left: build(leftIdx, depth + 1),
      right: build(rightIdx, depth + 1),
    };
  }

  function predictRow(node: CartNode, rowIdx: number): number {
    let cur = node;
    while (!cur.leaf) {
      const v = table.columns[cur.feature!][rowIdx];
      const goLeft = !Number.isFinite(v) ? cur.missingLeft! : v <= cur.threshold!;
      cur = goLeft ? cur.left! : cur.right!;
    }
    return cur.prob;
  }

  const root = build(Array.from(trainIdx), 0);

  const yTrain = new Uint8Array(trainIdx.length);
  const trainProb = new Float64Array(trainIdx.length);
  for (let k = 0; k < trainIdx.length; k++) {
    yTrain[k] = table.y[trainIdx[k]];
    trainProb[k] = predictRow(root, trainIdx[k]);
  }

  const yTest = new Uint8Array(testIdx.length);
  const testProb = new Float64Array(testIdx.length);
  for (let k = 0; k < testIdx.length; k++) {
    yTest[k] = table.y[testIdx[k]];
    testProb[k] = predictRow(root, testIdx[k]);
  }

  return {
    name: `Single Decision Tree (depth ${maxDepth})`,
    kind: "single_tree",
    trainAuc: rocAuc(yTrain, trainProb),
    testAuc: rocAuc(yTest, testProb),
    trainLoss: logLoss(yTrain, trainProb),
    testLoss: logLoss(yTest, testProb),
    testProb: Array.from(testProb),
    note: `Single CART tree (Gini, max depth ${maxDepth}, min leaf ${minLeaf}); no boosting.`,
  };
}
