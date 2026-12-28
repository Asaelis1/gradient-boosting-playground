import type { EncodedTable, TreeNodeJSON } from "../types";
import { r2Score } from "./metrics";

interface SurrNode {
  indices: Int32Array;
  value: number;
  feature: number;
  threshold: number;
  left: SurrNode | null;
  right: SurrNode | null;
}

function mean(target: Float64Array, indices: Int32Array): number {
  if (indices.length === 0) return 0;
  let s = 0;
  for (let k = 0; k < indices.length; k++) s += target[indices[k]];
  return s / indices.length;
}

function bestSplit(
  table: EncodedTable,
  target: Float64Array,
  indices: Int32Array,
  orders: Int32Array[],
  inNode: Uint8Array,
  minLeaf: number,
): { feature: number; threshold: number; gain: number } | null {
  const n = indices.length;
  const parentMu = mean(target, indices);
  let parentSse = 0;
  for (let k = 0; k < n; k++) {
    const d = target[indices[k]] - parentMu;
    parentSse += d * d;
  }

  let best: { feature: number; threshold: number; gain: number } | null = null;

  for (let f = 0; f < table.features.length; f++) {
    const col = table.columns[f];
    const order = orders[f];
    let nodeN = 0;
    let totalSum = 0;
    let totalSq = 0;
    let finiteN = 0;
    let missN = 0;
    let missSum = 0;
    let missSq = 0;
    for (let k = 0; k < order.length; k++) {
      const i = order[k];
      if (!inNode[i]) continue;
      const y = target[i];
      nodeN++;
      totalSum += y;
      totalSq += y * y;
      if (!Number.isFinite(col[i])) {
        missN++;
        missSum += y;
        missSq += y * y;
      } else {
        finiteN++;
      }
    }
    if (nodeN < 2 * minLeaf || finiteN < 2) continue;

    let leftN = missN;
    let leftSum = missSum;
    let leftSq = missSq;
    let prevX = Number.NaN;
    let seen = 0;
    for (let k = 0; k < order.length; k++) {
      const i = order[k];
      if (!inNode[i]) continue;
      const x = col[i];
      if (!Number.isFinite(x)) continue;
      if (seen > 0 && x !== prevX) {
        const rightN = nodeN - leftN;
        if (leftN >= minLeaf && rightN >= minLeaf) {
          const rightSum = totalSum - leftSum;
          const rightSq = totalSq - leftSq;
          const leftSse = leftSq - (leftSum * leftSum) / leftN;
          const rightSse = rightSq - (rightSum * rightSum) / rightN;
          const gain = parentSse - leftSse - rightSse;
          if (gain > 1e-12 && (best === null || gain > best.gain)) {
            best = { feature: f, threshold: 0.5 * (prevX + x), gain };
          }
        }
      }
      leftN++;
      leftSum += target[i];
      leftSq += target[i] * target[i];
      prevX = x;
      seen++;
    }
  }
  return best;
}

function partition(
  table: EncodedTable,
  indices: Int32Array,
  feature: number,
  threshold: number,
): { left: Int32Array; right: Int32Array } {
  const col = table.columns[feature];
  const left: number[] = [];
  const right: number[] = [];
  for (let k = 0; k < indices.length; k++) {
    const i = indices[k];
    const x = col[i];
    if (!Number.isFinite(x) || x <= threshold) left.push(i);
    else right.push(i);
  }
  return { left: Int32Array.from(left), right: Int32Array.from(right) };
}

function mark(inNode: Uint8Array, indices: Int32Array, value: number): void {
  for (let k = 0; k < indices.length; k++) inNode[indices[k]] = value;
}

function grow(
  table: EncodedTable,
  target: Float64Array,
  indices: Int32Array,
  orders: Int32Array[],
  inNode: Uint8Array,
  depth: number,
  maxDepth: number,
  minLeaf: number,
): SurrNode {
  const node: SurrNode = {
    indices,
    value: mean(target, indices),
    feature: -1,
    threshold: 0,
    left: null,
    right: null,
  };
  if (depth >= maxDepth || indices.length < 2 * minLeaf) return node;
  mark(inNode, indices, 1);
  const split = bestSplit(table, target, indices, orders, inNode, minLeaf);
  mark(inNode, indices, 0);
  if (!split) return node;
  const parts = partition(table, indices, split.feature, split.threshold);
  if (parts.left.length < minLeaf || parts.right.length < minLeaf) return node;
  node.feature = split.feature;
  node.threshold = split.threshold;
  node.left = grow(table, target, parts.left, orders, inNode, depth + 1, maxDepth, minLeaf);
  node.right = grow(table, target, parts.right, orders, inNode, depth + 1, maxDepth, minLeaf);
  return node;
}

function toJSON(node: SurrNode, table: EncodedTable): TreeNodeJSON {
  if (!node.left || !node.right || node.feature < 0) {
    return { leaf: true, value: node.value, n: node.indices.length };
  }
  const feat = table.features[node.feature];
  return {
    leaf: false,
    value: node.value,
    n: node.indices.length,
    feature: feat.name,
    group: feat.group,
    threshold: node.threshold,
    left: toJSON(node.left, table),
    right: toJSON(node.right, table),
  };
}

export function predictSurrogate(node: SurrNode, table: EncodedTable, rowIndex: number): number {
  let cur = node;
  while (cur.left && cur.right && cur.feature >= 0) {
    const x = table.columns[cur.feature][rowIndex];
    cur = !Number.isFinite(x) || x <= cur.threshold ? cur.left : cur.right;
  }
  return cur.value;
}

function sortedOrders(table: EncodedTable, trainIdx: Int32Array): Int32Array[] {
  const orders: Int32Array[] = [];
  for (let f = 0; f < table.features.length; f++) {
    const col = table.columns[f];
    const copy = Array.from(trainIdx);
    copy.sort((a, b) => {
      const xa = col[a];
      const xb = col[b];
      const fa = Number.isFinite(xa);
      const fb = Number.isFinite(xb);
      if (!fa && !fb) return a - b;
      if (!fa) return 1;
      if (!fb) return -1;
      return xa - xb || a - b;
    });
    orders.push(Int32Array.from(copy));
  }
  return orders;
}

export function fitSurrogate(
  table: EncodedTable,
  trainIdx: Int32Array,
  testIdx: Int32Array,
  ensembleProb: Float64Array,
  maxDepth = 4,
  minLeaf = 40,
): { tree: TreeNodeJSON; decisionMatch: number; r2: number; testPred: Float64Array } {
  const orders = sortedOrders(table, trainIdx);
  const inNode = new Uint8Array(table.n);
  const root = grow(table, ensembleProb, trainIdx, orders, inNode, 0, maxDepth, minLeaf);
  const pred = new Float64Array(testIdx.length);
  const actual = new Float64Array(testIdx.length);
  let match = 0;
  for (let k = 0; k < testIdx.length; k++) {
    const i = testIdx[k];
    const p = predictSurrogate(root, table, i);
    pred[k] = p;
    actual[k] = ensembleProb[i];
    if ((p >= 0.5) === (ensembleProb[i] >= 0.5)) match++;
  }
  return {
    tree: toJSON(root, table),
    decisionMatch: testIdx.length === 0 ? 0 : match / testIdx.length,
    r2: r2Score(actual, pred),
    testPred: pred,
  };
}
