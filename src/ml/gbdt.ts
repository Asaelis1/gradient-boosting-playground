import type { EncodedFeature, EncodedTable, Hyperparams, ImportanceItem, RegStats, TreeNodeJSON } from "../types";
import { logLoss, rocAuc, sigmoid } from "./metrics";
import { subsampleIndices } from "./split";

const MISSING_BIN_OFFSET = 1;

interface Binning {
  nBins: number[];
  missingBin: number[];
  edges: Float64Array[];
  binned: Uint8Array[];
}

interface HistBin {
  g: number;
  h: number;
  c: number;
}

interface Split {
  feature: number;
  bin: number;
  gain: number;
  missingLeft: boolean;
  leftN: number;
  rightN: number;
  missingOnly?: boolean;
}

interface Node {
  indices: Int32Array;
  sumG: number;
  sumH: number;
  value: number;
  split: Split | null;
  left: Node | null;
  right: Node | null;
  hist: HistBin[][] | null;
  /** Root = 0. */
  depth: number;
}

export interface FittedTree {
  root: Node;
  json: TreeNodeJSON;
  gains: Map<string, number>;
  /** Accepted splits per feature group in this tree. */
  splits: Map<string, number>;
  /** Final leaves whose best candidate had raw gain > 0 but was blocked by γ. */
  gammaBlocked: number;
  stops: { depth: number; leafBudget: number; minSamples: number; gain: number };
  eligibleTerminalNodes: number;
  l2LostSplits: number;
}

function quantileEdges(values: number[], maxBins: number): Float64Array {
  const finite = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (finite.length === 0) return new Float64Array([0]);
  const uniq: number[] = [];
  for (const v of finite) {
    if (uniq.length === 0 || v !== uniq[uniq.length - 1]) uniq.push(v);
  }
  if (uniq.length <= maxBins) {
    const edges = new Float64Array(Math.max(0, uniq.length - 1));
    for (let i = 0; i < uniq.length - 1; i++) edges[i] = 0.5 * (uniq[i] + uniq[i + 1]);
    return edges;
  }
  const edges: number[] = [];
  for (let b = 1; b < maxBins; b++) {
    const q = b / maxBins;
    const pos = q * (finite.length - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(finite.length - 1, lo + 1);
    const w = pos - lo;
    const edge = finite[lo] * (1 - w) + finite[hi] * w;
    if (edges.length === 0 || edge > edges[edges.length - 1]) edges.push(edge);
  }
  return Float64Array.from(edges);
}

function binValue(v: number, edges: Float64Array, missingBin: number): number {
  if (!Number.isFinite(v)) return missingBin;
  let lo = 0;
  let hi = edges.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (v <= edges[mid]) hi = mid;
    else lo = mid + 1;
  }
  return lo;
}

export function fitBinning(table: EncodedTable, trainIdx: Int32Array, maxBins: number): Binning {
  const nFeat = table.features.length;
  const nBins: number[] = [];
  const missingBin: number[] = [];
  const edges: Float64Array[] = [];
  const binned: Uint8Array[] = [];

  for (let f = 0; f < nFeat; f++) {
    const col = table.columns[f];
    const feat = table.features[f];
    let edge: Float64Array;
    if (feat.kind === "binary") {
      edge = new Float64Array([0.5]);
    } else {
      const trainVals: number[] = [];
      for (let i = 0; i < trainIdx.length; i++) trainVals.push(col[trainIdx[i]]);
      edge = quantileEdges(trainVals, maxBins);
    }
    const bins = edge.length + 1;
    const miss = bins; // last bin reserved for missing
    nBins.push(bins);
    missingBin.push(miss);
    edges.push(edge);
    const mapped = new Uint8Array(table.n);
    for (let i = 0; i < table.n; i++) mapped[i] = binValue(col[i], edge, miss);
    binned.push(mapped);
  }
  return { nBins, missingBin, edges, binned };
}

function softThreshold(sumG: number, l1: number): number {
  const mag = Math.max(0, Math.abs(sumG) - l1);
  return sumG >= 0 ? mag : -mag;
}

function nodeValue(sumG: number, sumH: number, l1: number, l2: number): number {
  return -softThreshold(sumG, l1) / (sumH + l2 + 1e-15);
}

function splitGain(sumG: number, sumH: number, leftG: number, leftH: number, l1: number, l2: number): number {
  const rightG = sumG - leftG;
  const rightH = sumH - leftH;
  const score = (g: number, h: number) => {
    const t = softThreshold(g, l1);
    return (t * t) / (h + l2 + 1e-15);
  };
  return 0.5 * (score(leftG, leftH) + score(rightG, rightH) - score(sumG, sumH));
}

function emptyHist(nFeat: number, missingBin: number[]): HistBin[][] {
  const hist: HistBin[][] = [];
  for (let f = 0; f < nFeat; f++) {
    const width = missingBin[f] + MISSING_BIN_OFFSET;
    const row: HistBin[] = new Array(width);
    for (let b = 0; b < width; b++) row[b] = { g: 0, h: 0, c: 0 };
    hist.push(row);
  }
  return hist;
}

function buildHist(
  indices: Int32Array,
  binned: Uint8Array[],
  grad: Float64Array,
  hess: Float64Array,
  missingBin: number[],
): HistBin[][] {
  const hist = emptyHist(binned.length, missingBin);
  for (let k = 0; k < indices.length; k++) {
    const i = indices[k];
    const g = grad[i];
    const h = hess[i];
    for (let f = 0; f < binned.length; f++) {
      const bin = hist[f][binned[f][i]];
      bin.g += g;
      bin.h += h;
      bin.c += 1;
    }
  }
  return hist;
}

function subtractHist(parent: HistBin[][], child: HistBin[][]): HistBin[][] {
  const out: HistBin[][] = [];
  for (let f = 0; f < parent.length; f++) {
    const row: HistBin[] = new Array(parent[f].length);
    for (let b = 0; b < parent[f].length; b++) {
      row[b] = {
        g: parent[f][b].g - child[f][b].g,
        h: parent[f][b].h - child[f][b].h,
        c: parent[f][b].c - child[f][b].c,
      };
    }
    out.push(row);
  }
  return out;
}

function bestSplit(
  hist: HistBin[][],
  sumG: number,
  sumH: number,
  n: number,
  nBins: number[],
  missingBin: number[],
  minLeaf: number,
  l1: number,
  l2: number,
  minSplitGain: number,
): { best: Split | null; bestRawGain: number } {
  let best: Split | null = null;
  // Best raw gain over every candidate that respects min-leaf, ignoring γ.
  let bestRawGain = -Infinity;
  for (let f = 0; f < hist.length; f++) {
    const bins = nBins[f];
    const miss = hist[f][missingBin[f]];
    const consider = (missingLeft: boolean) => {
      let leftG = missingLeft ? miss.g : 0;
      let leftH = missingLeft ? miss.h : 0;
      let leftN = missingLeft ? miss.c : 0;
      for (let b = 0; b < bins - 1; b++) {
        leftG += hist[f][b].g;
        leftH += hist[f][b].h;
        leftN += hist[f][b].c;
        const rightN = n - leftN;
        if (leftN < minLeaf || rightN < minLeaf) continue;
        const gain = splitGain(sumG, sumH, leftG, leftH, l1, l2);
        if (gain > bestRawGain) bestRawGain = gain;
        if (gain - minSplitGain > 0 && (best === null || gain > best.gain)) {
          best = { feature: f, bin: b, gain, missingLeft, leftN, rightN };
        }
      }
    };
    consider(true);
    if (miss.c > 0) consider(false);

    // Explicit pure missing-vs-observed candidate. The threshold loop never puts
    // every observed row on one side, and it runs zero times when all observed
    // rows share one value, so this candidate must be tested separately.
    const nObs = n - miss.c;
    if (miss.c >= minLeaf && nObs >= minLeaf) {
      for (const missingLeft of [true, false]) {
        const leftG = missingLeft ? miss.g : sumG - miss.g;
        const leftH = missingLeft ? miss.h : sumH - miss.h;
        const leftN = missingLeft ? miss.c : nObs;
        const gain = splitGain(sumG, sumH, leftG, leftH, l1, l2);
        if (gain > bestRawGain) bestRawGain = gain;
        if (gain - minSplitGain > 0 && (best === null || gain > best.gain)) {
          best = { feature: f, bin: -1, gain, missingLeft, leftN, rightN: n - leftN, missingOnly: true };
        }
      }
    }
  }
  return { best, bestRawGain };
}

function partition(
  indices: Int32Array,
  binned: Uint8Array,
  split: Split,
  missingBin: number,
): { left: Int32Array; right: Int32Array } {
  const left = new Int32Array(split.leftN);
  const right = new Int32Array(split.rightN);
  let li = 0;
  let ri = 0;
  for (let k = 0; k < indices.length; k++) {
    const i = indices[k];
    const bin = binned[i];
    const isMissing = bin === missingBin;
    const goLeft = split.missingOnly
      ? isMissing === split.missingLeft
      : isMissing
        ? split.missingLeft
        : bin <= split.bin;
    if (goLeft) left[li++] = i;
    else right[ri++] = i;
  }
  return { left, right };
}

function thresholdOf(edges: Float64Array, bin: number, kind: EncodedFeature["kind"]): number {
  if (kind === "binary") return 0.5;
  if (bin < edges.length) return edges[bin];
  return edges.length ? edges[edges.length - 1] : 0.5;
}

function toJSON(
  node: Node,
  features: EncodedFeature[],
  edges: Float64Array[],
  lr: number,
  l1: number,
): TreeNodeJSON {
  if (!node.split || !node.left || !node.right) {
    const value = node.value * lr;
    return {
      leaf: true,
      value,
      n: node.indices.length,
      // L1-zeroed only: alpha > 0, the leaf had a nonzero gradient, and |G| <= alpha.
      zeroed: l1 > 0 && Math.abs(node.sumG) > 1e-12 && Math.abs(node.sumG) <= l1,
      sumG: node.sumG,
      sumH: node.sumH,
      weight: node.value,
    };
  }
  const feat = features[node.split.feature];
  return {
    leaf: false,
    value: node.value * lr,
    n: node.indices.length,
    feature: feat.name,
    group: feat.group,
    threshold: node.split.missingOnly
      ? Number.POSITIVE_INFINITY
      : thresholdOf(edges[node.split.feature], node.split.bin, feat.kind),
    missingLeft: node.split.missingLeft,
    missingOnly: node.split.missingOnly ? true : undefined,
    gain: node.split.gain,
    sumG: node.sumG,
    sumH: node.sumH,
    leftG: node.left.sumG,
    leftH: node.left.sumH,
    rightG: node.right.sumG,
    rightH: node.right.sumH,
    weight: node.value,
    left: toJSON(node.left, features, edges, lr, l1),
    right: toJSON(node.right, features, edges, lr, l1),
  };
}

function collectGains(
  node: Node,
  features: EncodedFeature[],
  gains: Map<string, number>,
  splits: Map<string, number>,
): void {
  if (!node.split || !node.left || !node.right) return;
  const group = features[node.split.feature].group;
  gains.set(group, (gains.get(group) ?? 0) + node.split.gain);
  splits.set(group, (splits.get(group) ?? 0) + 1);
  collectGains(node.left, features, gains, splits);
  collectGains(node.right, features, gains, splits);
}

export function growTree(
  table: EncodedTable,
  binning: Binning,
  trainIdx: Int32Array,
  grad: Float64Array,
  hess: Float64Array,
  hyper: Hyperparams,
): FittedTree {
  const l1 = hyper.l1;
  const l2 = hyper.l2;
  const minSplitGain = hyper.minSplitGain;
  let sumG = 0;
  let sumH = 0;
  for (let k = 0; k < trainIdx.length; k++) {
    const i = trainIdx[k];
    sumG += grad[i];
    sumH += hess[i];
  }
  const root: Node = {
    indices: trainIdx,
    sumG,
    sumH,
    value: nodeValue(sumG, sumH, l1, l2),
    split: null,
    left: null,
    right: null,
    hist: buildHist(trainIdx, binning.binned, grad, hess, binning.missingBin),
    depth: 0,
  };

  const leaves: Node[] = [root];
  while (leaves.length < hyper.maxLeafNodes) {
    let bestLeaf = -1;
    let bestGain = minSplitGain;
    let bestSplitFound: Split | null = null;
    for (let i = 0; i < leaves.length; i++) {
      const leaf = leaves[i];
      if (!leaf.hist || leaf.indices.length < 2 * hyper.minSamplesLeaf) continue;
      if (leaf.depth >= hyper.maxDepth) continue;
      const split = bestSplit(
        leaf.hist,
        leaf.sumG,
        leaf.sumH,
        leaf.indices.length,
        binning.nBins,
        binning.missingBin,
        hyper.minSamplesLeaf,
        l1,
        l2,
        minSplitGain,
      );
      if (split.best && split.best.gain > bestGain) {
        bestGain = split.best.gain;
        bestLeaf = i;
        bestSplitFound = split.best;
      }
    }
    if (bestLeaf < 0 || !bestSplitFound) break;

    const leaf = leaves[bestLeaf];
    const split = bestSplitFound;
    const parts = partition(leaf.indices, binning.binned[split.feature], split, binning.missingBin[split.feature]);

    let leftG = 0;
    let leftH = 0;
    for (let k = 0; k < parts.left.length; k++) {
      const i = parts.left[k];
      leftG += grad[i];
      leftH += hess[i];
    }
    const rightG = leaf.sumG - leftG;
    const rightH = leaf.sumH - leftH;

    const leftHist = buildHist(parts.left, binning.binned, grad, hess, binning.missingBin);
    const rightHist = leaf.hist ? subtractHist(leaf.hist, leftHist) : buildHist(parts.right, binning.binned, grad, hess, binning.missingBin);

    const left: Node = {
      indices: parts.left,
      sumG: leftG,
      sumH: leftH,
      value: nodeValue(leftG, leftH, l1, l2),
      split: null,
      left: null,
      right: null,
      hist: leftHist,
      depth: leaf.depth + 1,
    };
    const right: Node = {
      indices: parts.right,
      sumG: rightG,
      sumH: rightH,
      value: nodeValue(rightG, rightH, l1, l2),
      split: null,
      left: null,
      right: null,
      hist: rightHist,
      depth: leaf.depth + 1,
    };
    leaf.split = split;
    leaf.left = left;
    leaf.right = right;
    leaf.hist = null;
    leaves.splice(bestLeaf, 1, left, right);
  }

  // Every leaf still open when growth stops is a final leaf. Count those whose best
  // candidate split had positive raw gain but lost it all to γ.
  let gammaBlocked = 0;
  if (minSplitGain > 0) {
    for (const leaf of leaves) {
      if (!leaf.hist || leaf.indices.length < 2 * hyper.minSamplesLeaf) continue;
      // A leaf stopped only by max depth was not blocked by γ.
      if (leaf.depth >= hyper.maxDepth) continue;
      const { bestRawGain } = bestSplit(
        leaf.hist,
        leaf.sumG,
        leaf.sumH,
        leaf.indices.length,
        binning.nBins,
        binning.missingBin,
        hyper.minSamplesLeaf,
        l1,
        l2,
        minSplitGain,
      );
      if (bestRawGain > 0 && bestRawGain - minSplitGain <= 0) gammaBlocked++;
    }
  }

  // Why each final leaf stopped growing, plus L2 counterfactuals on eligible leaves.
  const stops = { depth: 0, leafBudget: 0, minSamples: 0, gain: 0 };
  const budgetFull = leaves.length >= hyper.maxLeafNodes;
  let eligibleTerminalNodes = 0;
  let l2LostSplits = 0;
  for (const leaf of leaves) {
    if (leaf.depth >= hyper.maxDepth) {
      stops.depth++;
      continue;
    }
    if (leaf.indices.length < 2 * hyper.minSamplesLeaf || !leaf.hist) {
      stops.minSamples++;
      continue;
    }
    if (budgetFull) {
      stops.leafBudget++;
      continue;
    }
    stops.gain++;
    eligibleTerminalNodes++;
    if (l2 > 0) {
      const current = bestSplit(
        leaf.hist, leaf.sumG, leaf.sumH, leaf.indices.length,
        binning.nBins, binning.missingBin, hyper.minSamplesLeaf, l1, l2, minSplitGain,
      );
      const noL2 = bestSplit(
        leaf.hist, leaf.sumG, leaf.sumH, leaf.indices.length,
        binning.nBins, binning.missingBin, hyper.minSamplesLeaf, l1, 0, minSplitGain,
      );
      const passesNow = current.bestRawGain > minSplitGain;
      const passesNoL2 = noL2.bestRawGain > minSplitGain;
      if (!passesNow && passesNoL2) l2LostSplits++;
    }
  }

  const json = toJSON(root, table.features, binning.edges, hyper.learningRate, l1);
  const gains = new Map<string, number>();
  const splits = new Map<string, number>();
  collectGains(root, table.features, gains, splits);
  return { root, json, gains, splits, gammaBlocked, stops, eligibleTerminalNodes, l2LostSplits };
}

export function predictTreeRaw(node: Node, binnedRow: Uint8Array, missingBin: number[]): number {
  let cur = node;
  while (cur.split && cur.left && cur.right) {
    const f = cur.split.feature;
    const bin = binnedRow[f];
    const isMissing = bin === missingBin[f];
    const goLeft = cur.split.missingOnly
      ? isMissing === cur.split.missingLeft
      : isMissing
        ? cur.split.missingLeft
        : bin <= cur.split.bin;
    cur = goLeft ? cur.left : cur.right;
  }
  return cur.value;
}

export function binRow(values: Float64Array, binning: Binning): Uint8Array {
  const out = new Uint8Array(values.length);
  for (let f = 0; f < values.length; f++) {
    out[f] = binValue(values[f], binning.edges[f], binning.missingBin[f]);
  }
  return out;
}

export class GradientBooster {
  readonly table: EncodedTable;
  readonly hyper: Hyperparams;
  readonly trainIdx: Int32Array;
  readonly testIdx: Int32Array;
  readonly binning: Binning;
  readonly baseScore: number;
  readonly trees: FittedTree[] = [];
  readonly rawAll: Float64Array;
  readonly importance = new Map<string, number>();
  readonly splitCounts = new Map<string, number>();

  constructor(table: EncodedTable, trainIdx: Int32Array, testIdx: Int32Array, hyper: Hyperparams) {
    this.table = table;
    this.hyper = hyper;
    this.trainIdx = trainIdx;
    this.testIdx = testIdx;
    this.binning = fitBinning(table, trainIdx, 64);
    let pos = 0;
    for (let k = 0; k < trainIdx.length; k++) pos += table.y[trainIdx[k]];
    const p = Math.min(1 - 1e-6, Math.max(1e-6, pos / trainIdx.length));
    this.baseScore = Math.log(p / (1 - p));
    this.rawAll = new Float64Array(table.n);
    this.rawAll.fill(this.baseScore);
  }

  step(): FittedTree {
    const grad = new Float64Array(this.table.n);
    const hess = new Float64Array(this.table.n);
    for (let k = 0; k < this.trainIdx.length; k++) {
      const i = this.trainIdx[k];
      const p = sigmoid(this.rawAll[i]);
      grad[i] = p - this.table.y[i];
      hess[i] = Math.max(p * (1 - p), 1e-16);
    }
    const fitIdx = subsampleIndices(this.trainIdx, this.hyper.subsample, 17 + this.trees.length * 31);
    const tree = growTree(this.table, this.binning, fitIdx, grad, hess, this.hyper);
    this.trees.push(tree);
    for (const [g, gain] of tree.gains) {
      this.importance.set(g, (this.importance.get(g) ?? 0) + gain);
    }
    for (const [g, n] of tree.splits) {
      this.splitCounts.set(g, (this.splitCounts.get(g) ?? 0) + n);
    }
    const lr = this.hyper.learningRate;
    for (let i = 0; i < this.table.n; i++) {
      const row = new Uint8Array(this.table.features.length);
      for (let f = 0; f < row.length; f++) row[f] = this.binning.binned[f][i];
      this.rawAll[i] += lr * predictTreeRaw(tree.root, row, this.binning.missingBin);
    }
    return tree;
  }

  /** Every enabled feature group (except the constant bias fallback), sorted by gain. */
  importanceItems(): ImportanceItem[] {
    const groups: string[] = [];
    for (const f of this.table.features) {
      if (f.group === "bias" || groups.includes(f.group)) continue;
      groups.push(f.group);
    }
    const items = groups.map((group) => ({
      group,
      gain: this.importance.get(group) ?? 0,
      splits: this.splitCounts.get(group) ?? 0,
    }));
    items.sort((a, b) => b.gain - a.gain || b.splits - a.splits);
    return items;
  }

  regStats(): RegStats {
    const l1 = this.hyper.l1;
    const lambda = this.hyper.l2;
    let l1ZeroedLeaves = 0;
    let naturallyZeroLeaves = 0;
    let totalLeaves = 0;
    let gammaBlockedSplits = 0;
    let totalSplits = 0;
    let rootOnlyTrees = 0;
    let zeroUpdateRounds = 0;
    let l2LostSplits = 0;
    let eligibleTerminalNodes = 0;
    const stops = { depth: 0, leafBudget: 0, minSamples: 0, gain: 0 };
    const shrink: number[] = [];

    const visit = (node: TreeNodeJSON): { leaves: number; zero: number } => {
      if (node.leaf || !node.left || !node.right) {
        totalLeaves++;
        const g = Math.abs(node.sumG ?? 0);
        const h = node.sumH ?? 0;
        if (l1 > 0 && g > 1e-12 && g <= l1) l1ZeroedLeaves++;
        else if (Math.abs(node.weight ?? node.value) < 1e-12) naturallyZeroLeaves++;
        const shrunkG = Math.max(0, g - l1);
        if (shrunkG > 1e-12 && h > 0) shrink.push(lambda / (h + lambda));
        return { leaves: 1, zero: Math.abs(node.value) < 1e-12 ? 1 : 0 };
      }
      const l = visit(node.left);
      const r = visit(node.right);
      return { leaves: l.leaves + r.leaves, zero: l.zero + r.zero };
    };

    for (const tree of this.trees) {
      const c = visit(tree.json);
      if (tree.json.leaf || !tree.json.left || !tree.json.right) rootOnlyTrees++;
      if (c.leaves > 0 && c.zero === c.leaves) zeroUpdateRounds++;
      gammaBlockedSplits += tree.gammaBlocked;
      l2LostSplits += tree.l2LostSplits;
      eligibleTerminalNodes += tree.eligibleTerminalNodes;
      stops.depth += tree.stops.depth;
      stops.leafBudget += tree.stops.leafBudget;
      stops.minSamples += tree.stops.minSamples;
      stops.gain += tree.stops.gain;
    }
    for (const n of this.splitCounts.values()) totalSplits += n;

    shrink.sort((a, b) => a - b);
    const k = shrink.length;
    let median: number | null = null;
    if (k > 0) median = k % 2 ? shrink[(k - 1) / 2] : 0.5 * (shrink[k / 2 - 1] + shrink[k / 2]);
    const mean = k > 0 ? shrink.reduce((a, b) => a + b, 0) / k : null;

    return {
      l1ZeroedLeaves,
      gammaBlockedSplits,
      totalSplits,
      naturallyZeroLeaves,
      totalLeaves,
      l2EligibleLeaves: k,
      l2ShrinkageMedian: median,
      l2ShrinkageMean: mean,
      l2ShrinkageMin: k > 0 ? shrink[0] : null,
      l2ShrinkageMax: k > 0 ? shrink[k - 1] : null,
      l2LostSplits,
      eligibleTerminalNodes,
      rootOnlyTrees,
      zeroUpdateRounds,
      stoppedByDepth: stops.depth,
      stoppedByLeafBudget: stops.leafBudget,
      stoppedByMinSamples: stops.minSamples,
      stoppedByGain: stops.gain,
    };
  }

  predictRawEncoded(values: Float64Array, upTo = this.trees.length): number {
    const binned = binRow(values, this.binning);
    let raw = this.baseScore;
    const lr = this.hyper.learningRate;
    const last = Math.max(0, Math.min(upTo, this.trees.length));
    for (let t = 0; t < last; t++) raw += lr * predictTreeRaw(this.trees[t].root, binned, this.binning.missingBin);
    return raw;
  }

  rowContributions(rowIndex: number): { baseScore: number; updates: number[]; rawScore: number; probability: number } {
    const row = new Uint8Array(this.table.features.length);
    for (let f = 0; f < row.length; f++) row[f] = this.binning.binned[f][rowIndex];
    const updates = this.trees.map((tree) => this.hyper.learningRate * predictTreeRaw(tree.root, row, this.binning.missingBin));
    let raw = this.baseScore;
    for (const u of updates) raw += u;
    return { baseScore: this.baseScore, updates, rawScore: raw, probability: sigmoid(raw) };
  }

  residuals(upTo = this.trees.length): Float64Array {
    const out = new Float64Array(this.table.n);
    if (upTo >= this.trees.length) {
      for (let i = 0; i < this.table.n; i++) out[i] = Math.abs(this.table.y[i] - sigmoid(this.rawAll[i]));
      return out;
    }
    for (let i = 0; i < this.table.n; i++) {
      const row = new Uint8Array(this.table.features.length);
      for (let f = 0; f < row.length; f++) row[f] = this.binning.binned[f][i];
      let raw = this.baseScore;
      for (let t = 0; t < upTo; t++) raw += this.hyper.learningRate * predictTreeRaw(this.trees[t].root, row, this.binning.missingBin);
      out[i] = Math.abs(this.table.y[i] - sigmoid(raw));
    }
    return out;
  }

  probabilitiesUpTo(indices: Int32Array, upTo: number): Float64Array {
    const out = new Float64Array(indices.length);
    for (let k = 0; k < indices.length; k++) {
      const i = indices[k];
      const row = new Uint8Array(this.table.features.length);
      for (let f = 0; f < row.length; f++) row[f] = this.binning.binned[f][i];
      let raw = this.baseScore;
      for (let t = 0; t < upTo; t++) raw += this.hyper.learningRate * predictTreeRaw(this.trees[t].root, row, this.binning.missingBin);
      out[k] = sigmoid(raw);
    }
    return out;
  }

  probabilities(indices: Int32Array): Float64Array {
    const out = new Float64Array(indices.length);
    for (let k = 0; k < indices.length; k++) out[k] = sigmoid(this.rawAll[indices[k]]);
    return out;
  }


  /** Trace a specific row through tree #round (1-indexed) to get its exact first split and terminal leaf. */
  traceRowInTree(
    rowIndex: number,
    round: number,
  ): { firstSplit: TreeNodeJSON | null; leaf: TreeNodeJSON | null } {
    const idx = round - 1;
    if (idx < 0 || idx >= this.trees.length) return { firstSplit: null, leaf: null };
    const tree = this.trees[idx];
    const binned = new Uint8Array(this.table.features.length);
    for (let f = 0; f < binned.length; f++) binned[f] = this.binning.binned[f][rowIndex];

    let curNode = tree.root;
    let curJson = tree.json;
    let firstSplit: TreeNodeJSON | null = null;

    while (curNode.split && curNode.left && curNode.right && curJson.left && curJson.right) {
      if (firstSplit === null) firstSplit = curJson;
      const sp = curNode.split;
      const b = binned[sp.feature];
      let goLeft: boolean;
      if (b === this.binning.missingBin[sp.feature]) {
        goLeft = sp.missingLeft;
      } else if (sp.missingOnly) {
        goLeft = !sp.missingLeft;
      } else {
        goLeft = b <= sp.bin;
      }
      curNode = goLeft ? curNode.left : curNode.right;
      curJson = goLeft ? curJson.left : curJson.right;
    }
    return { firstSplit, leaf: curJson };
  }

  metrics() {
    const trainProb = this.probabilities(this.trainIdx);
    const testProb = this.probabilities(this.testIdx);
    const yTrain = new Uint8Array(this.trainIdx.length);
    const yTest = new Uint8Array(this.testIdx.length);
    for (let k = 0; k < this.trainIdx.length; k++) yTrain[k] = this.table.y[this.trainIdx[k]];
    for (let k = 0; k < this.testIdx.length; k++) yTest[k] = this.table.y[this.testIdx[k]];
    return {
      trees: this.trees.length,
      trainAuc: rocAuc(yTrain, trainProb),
      testAuc: rocAuc(yTest, testProb),
      trainLoss: logLoss(yTrain, trainProb),
      testLoss: logLoss(yTest, testProb),
      trainProb,
      testProb,
      yTrain,
      yTest,
    };
  }
}
