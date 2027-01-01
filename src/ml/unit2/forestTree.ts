import { logLoss, rocAuc, sigmoid } from "../metrics";
import { applyMedianImputer, fitMedianImputer, hasNonFinite } from "./impute";
import { stratifiedSplit } from "./live";

export interface DistillNode {
  feature: number;
  threshold: number;
  left?: DistillNode;
  right?: DistillNode;
  value: number;
  n: number;
}

export interface DistillRequest {
  x: number[][];
  y: number[];
  features: string[];
  dataset: "bank" | "credit" | "digits";
  multiclass: boolean;
  seed: number;
  studentDepth: number;
  syntheticCount: number;
  spread: number;
  forestTrees: number;
  forestDepth: number;
  boostRounds: number;
  learningRate: number;
  boostDepth: number;
  residualTarget: "true" | "forest";
  calibration: "none" | "platt" | "isotonic";
}

export interface DepthPoint {
  depth: number;
  fidelity: number;
  gap: number;
  auc: number | null;
  leaves: number;
}

export interface RoundPoint {
  round: number;
  studentAuc: number | null;
  scratchAuc: number | null;
}

export interface CompareRow {
  name: string;
  auc: number | null;
  fidelity: number | null;
  gap: number | null;
  note: string;
}

export interface DistillResult {
  forestAuc: number | null;
  forestValAuc: number | null;
  depths: DepthPoint[];
  student: DistillNode;
  studentLeaves: number;
  structureBefore: string;
  structureAfter: string;
  rows: CompareRow[];
  rounds: RoundPoint[];
  earlyStopRound: number;
  earlyStopAuc: number | null;
  nFit: number;
  nVal: number;
  nTest: number;
  metric: "auc" | "accuracy";
  fitMs: number;
}

function rng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clipProb(p: number): number {
  return Math.min(1 - 1e-6, Math.max(1e-6, p));
}

function logit(p: number): number {
  const q = clipProb(p);
  return Math.log(q / (1 - q));
}

function mean(values: number[]): number {
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
}

function variance(values: number[], idx: number[]): number {
  if (!idx.length) return 0;
  let sum = 0;
  for (const i of idx) sum += values[i];
  const mu = sum / idx.length;
  let ss = 0;
  for (const i of idx) ss += (values[i] - mu) ** 2;
  return ss / idx.length;
}

function buildRegTree(x: number[][], target: number[], idx: number[], depth: number, maxDepth: number, maxFeatures: number, rand: () => number): DistillNode {
  const value = mean(idx.map((i) => target[i]));
  const leaf: DistillNode = { feature: -1, threshold: 0, value, n: idx.length };
  if (depth >= maxDepth || idx.length < 8) return leaf;
  const features = x[0].map((_, j) => j);
  for (let i = features.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [features[i], features[j]] = [features[j], features[i]];
  }
  const chosen = features.slice(0, Math.max(1, Math.min(maxFeatures, features.length)));
  const parent = variance(target, idx);
  let bestGain = 0;
  let bestFeature = -1;
  let bestThreshold = 0;
  for (const feature of chosen) {
    const order = idx.slice().sort((a, b) => x[a][feature] - x[b][feature] || a - b);
    const step = maxFeatures >= (x[0]?.length ?? 1) ? 1 : Math.max(1, Math.floor(order.length / 16));
    for (let k = step; k < order.length; k += step) {
      if (x[order[k - 1]][feature] === x[order[k]][feature]) continue;
      const threshold = (x[order[k - 1]][feature] + x[order[k]][feature]) / 2;
      const left: number[] = [];
      const right: number[] = [];
      for (const i of idx) (x[i][feature] <= threshold ? left : right).push(i);
      if (left.length < 4 || right.length < 4) continue;
      const gain = parent - (left.length * variance(target, left) + right.length * variance(target, right)) / idx.length;
      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = feature;
        bestThreshold = threshold;
      }
    }
  }
  if (bestFeature < 0) return leaf;
  const leftIdx: number[] = [];
  const rightIdx: number[] = [];
  for (const i of idx) (x[i][bestFeature] <= bestThreshold ? leftIdx : rightIdx).push(i);
  return {
    feature: bestFeature,
    threshold: bestThreshold,
    value,
    n: idx.length,
    left: buildRegTree(x, target, leftIdx, depth + 1, maxDepth, maxFeatures, rand),
    right: buildRegTree(x, target, rightIdx, depth + 1, maxDepth, maxFeatures, rand),
  };
}

export function predictTree(node: DistillNode, row: number[]): number {
  let current = node;
  while (current.feature >= 0 && current.left && current.right) {
    current = row[current.feature] <= current.threshold ? current.left : current.right;
  }
  return current.value;
}

export function treeSignature(node: DistillNode): string {
  if (node.feature < 0 || !node.left || !node.right) return "L";
  return `(${node.feature}:${node.threshold.toFixed(6)}${treeSignature(node.left)}${treeSignature(node.right)})`;
}

export function countLeaves(node: DistillNode): number {
  if (node.feature < 0 || !node.left || !node.right) return 1;
  return countLeaves(node.left) + countLeaves(node.right);
}

function cloneTree(node: DistillNode): DistillNode {
  return {
    feature: node.feature,
    threshold: node.threshold,
    value: node.value,
    n: node.n,
    left: node.left ? cloneTree(node.left) : undefined,
    right: node.right ? cloneTree(node.right) : undefined,
  };
}

function refitLeaves(node: DistillNode, x: number[][], y: number[], idx: number[]): void {
  if (node.feature < 0 || !node.left || !node.right) {
    node.value = idx.length ? mean(idx.map((i) => y[i])) : node.value;
    node.n = idx.length;
    return;
  }
  const left: number[] = [];
  const right: number[] = [];
  for (const i of idx) (x[i][node.feature] <= node.threshold ? left : right).push(i);
  refitLeaves(node.left, x, y, left);
  refitLeaves(node.right, x, y, right);
}

interface Forest {
  trees: DistillNode[];
  predict: (rows: number[][]) => number[];
}

function fitProbForest(x: number[][], y: number[], trees: number, maxDepth: number, seed: number, multiclass: boolean): Forest {
  const rand = rng(seed);
  const fitted: DistillNode[] = [];
  const maxFeatures = Math.max(1, Math.round(Math.sqrt(x[0]?.length ?? 1)));
  const target = multiclass ? y.map((label) => label) : y;
  for (let t = 0; t < trees; t++) {
    const sample = Array.from({ length: x.length }, () => Math.floor(rand() * x.length));
    const xs = sample.map((i) => x[i]);
    const ys = sample.map((i) => target[i]);
    fitted.push(buildRegTree(xs, ys, xs.map((_, i) => i), 0, maxDepth, maxFeatures, rand));
  }
  return {
    trees: fitted,
    predict: (rows) => rows.map((row) => mean(fitted.map((tree) => predictTree(tree, row)))),
  };
}

function columnStats(x: number[][]): { mean: number[]; sd: number[] } {
  const d = x[0]?.length ?? 0;
  const mu = Array(d).fill(0);
  for (const row of x) for (let j = 0; j < d; j++) mu[j] += row[j];
  for (let j = 0; j < d; j++) mu[j] /= x.length || 1;
  const sd = Array(d).fill(0);
  for (const row of x) for (let j = 0; j < d; j++) sd[j] += (row[j] - mu[j]) ** 2;
  for (let j = 0; j < d; j++) sd[j] = Math.sqrt(sd[j] / (x.length || 1)) || 1;
  return { mean: mu, sd };
}

function syntheticRows(x: number[][], count: number, spread: number, rand: () => number): number[][] {
  if (count <= 0 || !x.length) return [];
  const stats = columnStats(x);
  const rows: number[][] = [];
  for (let n = 0; n < count; n++) {
    const base = x[Math.floor(rand() * x.length)];
    rows.push(base.map((value, j) => {
      const u = Math.max(1e-12, rand());
      const v = rand();
      const z = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
      return value + spread * stats.sd[j] * z;
    }));
  }
  return rows;
}

function hardAgree(a: number[], b: number[], multiclass: boolean): number {
  let hit = 0;
  for (let i = 0; i < a.length; i++) {
    const left = multiclass ? Math.round(a[i]) : a[i] >= 0.5 ? 1 : 0;
    const right = multiclass ? Math.round(b[i]) : b[i] >= 0.5 ? 1 : 0;
    if (left === right) hit++;
  }
  return a.length ? hit / a.length : 0;
}

function meanAbs(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += Math.abs(a[i] - b[i]);
  return a.length ? sum / a.length : 0;
}

function scoreOf(y: number[], pred: number[], multiclass: boolean): number | null {
  if (!multiclass) return rocAuc(y, pred);
  let hit = 0;
  for (let i = 0; i < y.length; i++) if (Math.round(pred[i]) === y[i]) hit++;
  return y.length ? hit / y.length : null;
}

function fitPlatt(scores: number[], y: number[]): { a: number; b: number } {
  let a = 1;
  let b = 0;
  for (let step = 0; step < 200; step++) {
    let ga = 0;
    let gb = 0;
    for (let i = 0; i < scores.length; i++) {
      const p = sigmoid(a * logit(scores[i]) + b);
      const err = p - y[i];
      ga += err * logit(scores[i]);
      gb += err;
    }
    a -= (0.1 * ga) / scores.length;
    b -= (0.1 * gb) / scores.length;
  }
  return { a, b };
}

function applyPlatt(scores: number[], model: { a: number; b: number }): number[] {
  return scores.map((score) => sigmoid(model.a * logit(score) + model.b));
}

function fitIsotonic(scores: number[], y: number[]): { x: number; y: number }[] {
  const order = scores.map((score, i) => ({ score, y: y[i] })).sort((a, b) => a.score - b.score || a.y - b.y);
  const blocks = order.map((row) => ({ x: row.score, sum: row.y, n: 1 }));
  let i = 0;
  while (i < blocks.length - 1) {
    const left = blocks[i].sum / blocks[i].n;
    const right = blocks[i + 1].sum / blocks[i + 1].n;
    if (left <= right) {
      i++;
      continue;
    }
    blocks[i] = { x: blocks[i + 1].x, sum: blocks[i].sum + blocks[i + 1].sum, n: blocks[i].n + blocks[i + 1].n };
    blocks.splice(i + 1, 1);
    if (i > 0) i--;
  }
  return blocks.map((block) => ({ x: block.x, y: block.sum / block.n }));
}

function applyIsotonic(scores: number[], knots: { x: number; y: number }[]): number[] {
  return scores.map((score) => {
    let chosen = knots[0]?.y ?? score;
    for (const knot of knots) {
      if (score >= knot.x) chosen = knot.y;
      else break;
    }
    return chosen;
  });
}

function newtonLeaf(residual: number[], hess: number[], idx: number[]): number {
  let g = 0;
  let h = 0;
  for (const i of idx) {
    g += residual[i];
    h += hess[i];
  }
  return h > 1e-8 ? g / h : 0;
}

function buildNewtonTree(x: number[][], residual: number[], hess: number[], idx: number[], depth: number, maxDepth: number, rand: () => number): DistillNode {
  const value = newtonLeaf(residual, hess, idx);
  const leaf: DistillNode = { feature: -1, threshold: 0, value, n: idx.length };
  if (depth >= maxDepth || idx.length < 8) return leaf;
  const parentGain = (() => {
    let g = 0;
    let h = 0;
    for (const i of idx) {
      g += residual[i];
      h += hess[i];
    }
    return h > 1e-8 ? (g * g) / h : 0;
  })();
  let bestGain = 0;
  let bestFeature = -1;
  let bestThreshold = 0;
  const features = x[0].map((_, j) => j);
  for (const feature of features) {
    const order = idx.slice().sort((a, b) => x[a][feature] - x[b][feature] || a - b);
    const step = Math.max(1, Math.floor(order.length / 12));
    for (let k = step; k < order.length; k += step) {
      if (x[order[k - 1]][feature] === x[order[k]][feature]) continue;
      const threshold = (x[order[k - 1]][feature] + x[order[k]][feature]) / 2;
      const left: number[] = [];
      const right: number[] = [];
      for (const i of idx) (x[i][feature] <= threshold ? left : right).push(i);
      if (left.length < 4 || right.length < 4) continue;
      const gainOf = (part: number[]) => {
        let g = 0;
        let h = 0;
        for (const i of part) {
          g += residual[i];
          h += hess[i];
        }
        return h > 1e-8 ? (g * g) / h : 0;
      };
      const gain = gainOf(left) + gainOf(right) - parentGain;
      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = feature;
        bestThreshold = threshold;
      }
    }
  }
  void rand;
  if (bestFeature < 0) return leaf;
  const leftIdx: number[] = [];
  const rightIdx: number[] = [];
  for (const i of idx) (x[i][bestFeature] <= bestThreshold ? leftIdx : rightIdx).push(i);
  return {
    feature: bestFeature,
    threshold: bestThreshold,
    value,
    n: idx.length,
    left: buildNewtonTree(x, residual, hess, leftIdx, depth + 1, maxDepth, rand),
    right: buildNewtonTree(x, residual, hess, rightIdx, depth + 1, maxDepth, rand),
  };
}

function boostFrom(
  xFit: number[][],
  startLogit: number[],
  rounds: number,
  learningRate: number,
  depth: number,
  seed: number,
  target: "true" | "forest",
  yFit: number[],
  forestFit: number[],
): { trees: DistillNode[]; predictLogit: (rows: number[][], start: number[]) => number[] } {
  const rand = rng(seed);
  const trees: DistillNode[] = [];
  const logits = startLogit.slice();
  const idx = xFit.map((_, i) => i);
  for (let round = 0; round < rounds; round++) {
    const residual = logits.map((value, i) => {
      const p = sigmoid(value);
      return target === "true" ? yFit[i] - p : forestFit[i] - p;
    });
    const hess = logits.map((value) => {
      const p = sigmoid(value);
      return Math.max(1e-6, p * (1 - p));
    });
    const tree = buildNewtonTree(xFit, residual, hess, idx, 0, depth, rand);
    trees.push(tree);
    for (let i = 0; i < logits.length; i++) logits[i] += learningRate * predictTree(tree, xFit[i]);
  }
  return {
    trees,
    predictLogit: (rows, start) => rows.map((row, i) => start[i] + trees.reduce((sum, tree) => sum + learningRate * predictTree(tree, row), 0)),
  };
}

export function runDistillation(request: DistillRequest): DistillResult {
  const started = Date.now();
  const outer = stratifiedSplit(request.y, 0.3, request.seed);
  const yTrain = outer.train.map((i) => request.y[i]);
  const inner = stratifiedSplit(yTrain, 0.25, request.seed + 17);
  const fitIdx = inner.train.map((i) => outer.train[i]);
  const valIdx = inner.test.map((i) => outer.train[i]);
  const testIdx = outer.test;
  let xFit = fitIdx.map((i) => request.x[i]);
  let xVal = valIdx.map((i) => request.x[i]);
  let xTest = testIdx.map((i) => request.x[i]);
  const yFit = fitIdx.map((i) => request.y[i]);
  const yVal = valIdx.map((i) => request.y[i]);
  const yTest = testIdx.map((i) => request.y[i]);
  if (hasNonFinite(xFit) || hasNonFinite(xVal) || hasNonFinite(xTest)) {
    const medians = fitMedianImputer(xFit);
    xFit = applyMedianImputer(medians, xFit);
    xVal = applyMedianImputer(medians, xVal);
    xTest = applyMedianImputer(medians, xTest);
  }

  const forest = fitProbForest(xFit, yFit, request.forestTrees, request.forestDepth, request.seed, request.multiclass);
  const forestFit = forest.predict(xFit);
  const forestVal = forest.predict(xVal);
  const forestTest = forest.predict(xTest);
  const rand = rng(request.seed + 91);
  const synth = syntheticRows(xFit, request.syntheticCount, request.spread, rand);
  const synthTarget = forest.predict(synth);
  const distillX = xFit.concat(synth);
  const distillY = forestFit.concat(synthTarget);
  const distillIdx = distillX.map((_, i) => i);

  const depths: DepthPoint[] = [];
  const students = new Map<number, DistillNode>();
  for (let depth = 2; depth <= 8; depth++) {
    const tree = buildRegTree(distillX, distillY, distillIdx, 0, depth, distillX[0]?.length ?? 1, rng(request.seed + depth));
    students.set(depth, tree);
    const pred = xVal.map((row) => predictTree(tree, row));
    depths.push({
      depth,
      fidelity: hardAgree(pred, forestVal, request.multiclass),
      gap: meanAbs(pred, forestVal),
      auc: scoreOf(yVal, pred, request.multiclass),
      leaves: countLeaves(tree),
    });
  }

  const student = students.get(request.studentDepth) ?? students.get(4)!;
  const structureBefore = treeSignature(student);
  const refit = cloneTree(student);
  refitLeaves(refit, xFit, yFit, xFit.map((_, i) => i));
  const structureAfter = treeSignature(refit);

  const studentTest = xTest.map((row) => predictTree(student, row));
  const refitTest = xTest.map((row) => predictTree(refit, row));
  const refitVal = xVal.map((row) => predictTree(refit, row));

  let calibrated = refitTest;
  let calibrationNote = "no calibration";
  if (!request.multiclass && request.calibration === "platt") {
    const model = fitPlatt(refitVal, yVal);
    calibrated = applyPlatt(refitTest, model);
    calibrationNote = "Platt scaling fitted on the validation split";
  } else if (!request.multiclass && request.calibration === "isotonic") {
    const knots = fitIsotonic(refitVal, yVal);
    calibrated = applyIsotonic(refitTest, knots);
    calibrationNote = "isotonic calibration fitted on the validation split";
  }

  const fidelity = (pred: number[]) => hardAgree(pred, forestTest, request.multiclass);
  const gap = (pred: number[]) => meanAbs(pred, forestTest);
  const rows: CompareRow[] = [
    { name: "Forest", auc: scoreOf(yTest, forestTest, request.multiclass), fidelity: 1, gap: 0, note: "teacher, fitted on the fit split" },
    { name: `Student tree, depth ${request.studentDepth}`, auc: scoreOf(yTest, studentTest, request.multiclass), fidelity: fidelity(studentTest), gap: gap(studentTest), note: "distilled from forest probabilities" },
    { name: "Student, leaves refit on true labels", auc: scoreOf(yTest, refitTest, request.multiclass), fidelity: fidelity(refitTest), gap: gap(refitTest), note: "same splits; leaf values replaced by fit-split label means" },
  ];
  const rounds: RoundPoint[] = [];
  let bestRound = 0;
  let earlyStopAuc: number | null = null;

  if (!request.multiclass) {
    if (request.calibration !== "none") {
      rows.push({ name: `Student refit + ${request.calibration}`, auc: scoreOf(yTest, calibrated, request.multiclass), fidelity: fidelity(calibrated), gap: gap(calibrated), note: calibrationNote });
    }
    const studentFitLogit = xFit.map((row) => logit(predictTree(student, row)));
    const studentTestLogit = xTest.map((row) => logit(predictTree(student, row)));
    const base = logit(mean(yFit));
    const scratchStart = xFit.map(() => base);
    const studentBoost = boostFrom(xFit, studentFitLogit, request.boostRounds, request.learningRate, request.boostDepth, request.seed + 3, request.residualTarget, yFit, forestFit);
    const scratchBoost = boostFrom(xFit, scratchStart, request.boostRounds, request.learningRate, request.boostDepth, request.seed + 5, "true", yFit, forestFit);
    for (let round = 0; round <= request.boostRounds; round++) {
      const studentTrees = studentBoost.trees.slice(0, round);
      const scratchTrees = scratchBoost.trees.slice(0, round);
      const studentPred = xTest.map((row, i) => sigmoid(studentTestLogit[i] + studentTrees.reduce((sum, tree) => sum + request.learningRate * predictTree(tree, row), 0)));
      const scratchPred = xTest.map((row) => sigmoid(base + scratchTrees.reduce((sum, tree) => sum + request.learningRate * predictTree(tree, row), 0)));
      rounds.push({
        round,
        studentAuc: scoreOf(yTest, studentPred, false),
        scratchAuc: scoreOf(yTest, scratchPred, false),
      });
    }
    let bestLoss = Infinity;
    for (let round = 0; round <= request.boostRounds; round++) {
      const trees = scratchBoost.trees.slice(0, round);
      const pred = xVal.map((row) => sigmoid(base + trees.reduce((sum, tree) => sum + request.learningRate * predictTree(tree, row), 0)));
      const loss = logLoss(yVal, pred);
      if (loss < bestLoss) {
        bestLoss = loss;
        bestRound = round;
      }
    }
    const earlyTrees = scratchBoost.trees.slice(0, bestRound);
    const earlyPred = xTest.map((row) => sigmoid(base + earlyTrees.reduce((sum, tree) => sum + request.learningRate * predictTree(tree, row), 0)));
    earlyStopAuc = scoreOf(yTest, earlyPred, false);
    const boostedTest = xTest.map((row, i) => sigmoid(studentBoost.predictLogit([row], [studentTestLogit[i]])[0]));
    const boostedFit = xFit.map((row, i) => sigmoid(studentBoost.predictLogit([row], [studentFitLogit[i]])[0]));
    const boostedSynth = synth.map((row) => sigmoid(logit(predictTree(student, row)) + studentBoost.trees.reduce((sum, tree) => sum + request.learningRate * predictTree(tree, row), 0)));
    const redistil = buildRegTree(xFit.concat(synth), boostedFit.concat(boostedSynth), distillIdx, 0, request.studentDepth, distillX[0]?.length ?? 1, rng(request.seed + 11));
    const redistilTest = xTest.map((row) => predictTree(redistil, row));
    const scratchTest = xTest.map((row) => sigmoid(scratchBoost.predictLogit([row], [base])[0]));
    rows.push(
      { name: `Student + ${request.boostRounds} residual trees`, auc: scoreOf(yTest, boostedTest, false), fidelity: fidelity(boostedTest), gap: gap(boostedTest), note: request.residualTarget === "forest" ? "residuals against forest probabilities" : "residuals against true labels" },
      { name: "Boost, then re-distil", auc: scoreOf(yTest, redistilTest, false), fidelity: fidelity(redistilTest), gap: gap(redistilTest), note: "one tree fitted to the boosted model" },
      { name: `Boosting from scratch, ${request.boostRounds} trees`, auc: scoreOf(yTest, scratchTest, false), fidelity: fidelity(scratchTest), gap: gap(scratchTest), note: "same depth, learning rate, and tree count; true labels" },
      { name: `Boosting from scratch, early stop at ${bestRound}`, auc: earlyStopAuc, fidelity: fidelity(earlyPred), gap: gap(earlyPred), note: "tree count chosen on validation log-loss" },
    );
  }

  return {
    forestAuc: scoreOf(yTest, forestTest, request.multiclass),
    forestValAuc: scoreOf(yVal, forestVal, request.multiclass),
    depths,
    student,
    studentLeaves: countLeaves(student),
    structureBefore,
    structureAfter,
    rows,
    rounds,
    earlyStopRound: bestRound,
    earlyStopAuc,
    nFit: xFit.length,
    nVal: xVal.length,
    nTest: xTest.length,
    metric: request.multiclass ? "accuracy" : "auc",
    fitMs: Date.now() - started,
  };
}

export function renderTree(node: DistillNode, features: string[], indent = ""): string {
  if (node.feature < 0 || !node.left || !node.right) return `${indent}leaf  p=${node.value.toFixed(3)}  n=${node.n}`;
  const name = features[node.feature] ?? `x${node.feature}`;
  const threshold = Math.abs(node.threshold) >= 100 ? node.threshold.toFixed(0) : node.threshold.toFixed(3);
  return [
    `${indent}${name} <= ${threshold}`,
    renderTree(node.left, features, `${indent}  `),
    `${indent}${name} > ${threshold}`,
    renderTree(node.right, features, `${indent}  `),
  ].join("\n");
}
