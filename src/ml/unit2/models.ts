import { rocAuc } from "../metrics";
import { fitStandardScaler, transformStandard } from "./scaler";

export interface FitResult {
  name: string;
  trainScore: number | null;
  testScore: number | null;
  predict: (rows: number[][]) => number[];
  note: string;
  algorithm: string;
  backend: string;
  metric: "auc" | "accuracy";
}

function classCount(y: number[]): number {
  let max = 1;
  for (const label of y) if (label > max) max = label;
  return max + 1;
}

function impurity(y: number[], idx: number[], weights: number[] | undefined, classes: number): { impurity: number; mass: number; prob: number; label: number } {
  const counts = Array(classes).fill(0);
  let mass = 0;
  for (const i of idx) {
    const w = weights ? weights[i] : 1;
    counts[y[i]] = (counts[y[i]] ?? 0) + w;
    mass += w;
  }
  if (!mass) return { impurity: 0, mass: 0, prob: 0, label: 0 };
  let sumSq = 0;
  let label = 0;
  for (let c = 0; c < classes; c++) {
    const p = counts[c] / mass;
    sumSq += p * p;
    if (counts[c] > counts[label]) label = c;
  }
  const prob = classes <= 2 ? counts[1] / mass : label;
  return { impurity: 1 - sumSq, mass, prob, label };
}

interface Node {
  feature: number;
  threshold: number;
  left?: Node;
  right?: Node;
  prob: number;
  label: number;
}

function buildTree(x: number[][], y: number[], idx: number[], depth: number, maxDepth: number, maxFeatures: number, rand: () => number, weights?: number[], classes = 2): Node {
  const parentStats = impurity(y, idx, weights, classes);
  const leaf = { feature: -1, threshold: 0, prob: parentStats.prob, label: parentStats.label };
  const pure = parentStats.impurity <= 1e-12;
  if (depth >= maxDepth || idx.length < 4 || pure) return leaf;
  const features = x[0].map((_, j) => j);
  for (let i = features.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [features[i], features[j]] = [features[j], features[i]];
  }
  const chosen = features.slice(0, Math.max(1, Math.min(maxFeatures, features.length)));
  let bestGain = 0;
  let bestFeature = -1;
  let bestThreshold = 0;
  const parent = parentStats.impurity;
  for (const feature of chosen) {
    const values = idx.map((i) => x[i][feature]).sort((a, b) => a - b);
    const step = maxDepth <= 1 ? 1 : Math.max(1, Math.floor(values.length / 12));
    for (let k = step; k < values.length; k += step) {
      const threshold = (values[k - 1] + values[k]) / 2;
      const left: number[] = [];
      const right: number[] = [];
      for (const i of idx) (x[i][feature] <= threshold ? left : right).push(i);
      if (!left.length || !right.length) continue;
      const leftStats = impurity(y, left, weights, classes);
      const rightStats = impurity(y, right, weights, classes);
      const gain = parent - (leftStats.mass * leftStats.impurity + rightStats.mass * rightStats.impurity) / parentStats.mass;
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
    prob: parentStats.prob,
    label: parentStats.label,
    left: buildTree(x, y, leftIdx, depth + 1, maxDepth, maxFeatures, rand, weights, classes),
    right: buildTree(x, y, rightIdx, depth + 1, maxDepth, maxFeatures, rand, weights, classes),
  };
}

function treeLeaf(node: Node, row: number[]): Node {
  let current = node;
  while (current.feature >= 0 && current.left && current.right) {
    current = row[current.feature] <= current.threshold ? current.left : current.right;
  }
  return current;
}

function treeProb(node: Node, row: number[]): number {
  return treeLeaf(node, row).prob;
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

function score(y: number[], prob: number[], multiclass: boolean): number | null {
  if (!multiclass) return rocAuc(y, prob);
  let hit = 0;
  for (let i = 0; i < y.length; i++) if (Math.round(prob[i]) === y[i]) hit++;
  return y.length ? hit / y.length : null;
}

export function fitDummy(yTrain: number[], yTest: number[], multiclass: boolean): FitResult {
  const counts = new Map<number, number>();
  for (const label of yTrain) counts.set(label, (counts.get(label) ?? 0) + 1);
  let best = yTrain[0] ?? 0;
  for (const [label, count] of counts) if (count > (counts.get(best) ?? 0)) best = label;
  const predict = (rows: number[][]) => rows.map(() => (multiclass ? best : 0));
  return {
    name: "Approve / majority baseline",
    trainScore: score(yTrain, predict(yTrain.map(() => [0])), multiclass),
    testScore: score(yTest, yTest.map(() => (multiclass ? best : 0)), multiclass),
    predict,
    note: "most_frequent. Binary AUC is 0.5 because every score is equal.",
    algorithm: "majority baseline",
    backend: "TypeScript",
    metric: multiclass ? "accuracy" : "auc",
  };
}

export function fitLogistic(xTrain: number[][], yTrain: number[], xTest: number[][], yTest: number[], maxIter = 5000): FitResult {
  const d = xTrain[0]?.length ?? 0;
  const scaler = fitStandardScaler(xTrain);
  const scale = (row: number[]) => transformStandard(scaler, [row])[0];
  const xs = transformStandard(scaler, xTrain);
  const w = Array(d).fill(0);
  let b = 0;
  const steps = Math.min(maxIter, 400);
  for (let step = 0; step < steps; step++) {
    const gw = Array(d).fill(0);
    let gb = 0;
    for (let i = 0; i < xs.length; i++) {
      let z = b;
      for (let j = 0; j < d; j++) z += w[j] * xs[i][j];
      const p = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
      const err = p - yTrain[i];
      gb += err;
      for (let j = 0; j < d; j++) gw[j] += err * xs[i][j];
    }
    const lr = 0.1;
    b -= (lr * gb) / xs.length;
    for (let j = 0; j < d; j++) w[j] -= (lr * gw[j]) / xs.length;
  }
  const predict = (rows: number[][]) => rows.map((row) => {
    const zrow = scale(row);
    let z = b;
    for (let j = 0; j < d; j++) z += w[j] * zrow[j];
    return 1 / (1 + Math.exp(-z));
  });
  return {
    name: "Logistic regression",
    trainScore: rocAuc(yTrain, predict(xTrain)),
    testScore: rocAuc(yTest, predict(xTest)),
    predict,
    note: `Population StandardScaler fitted on training rows only. Notebook max_iter 5000; this live fit uses ${steps} gradient steps.`,
    algorithm: "logistic regression",
    backend: "TypeScript",
    metric: "auc",
  };
}

export function fitTree(xTrain: number[][], yTrain: number[], xTest: number[][], yTest: number[], maxDepth: number, seed = 1, multiclass = false): FitResult {
  const classes = multiclass ? classCount(yTrain) : 2;
  const idx = xTrain.map((_, i) => i);
  const tree = buildTree(xTrain, yTrain, idx, 0, maxDepth, xTrain[0]?.length ?? 1, rng(seed), undefined, classes);
  const predict = (rows: number[][]) => rows.map((row) => (multiclass ? treeLeaf(tree, row).label : treeProb(tree, row)));
  return {
    name: maxDepth >= 40 ? "Tree, unlimited-style depth" : `Tree, max_depth ${maxDepth}`,
    trainScore: score(yTrain, predict(xTrain), multiclass),
    testScore: score(yTest, predict(xTest), multiclass),
    predict,
    note: multiclass
      ? "Live TypeScript tree with multiclass leaf votes. The score is accuracy."
      : "Live TypeScript tree on the current sample. Notebook unlimited tree: train AUC 1.000, test AUC 0.598.",
    algorithm: multiclass ? "multiclass decision tree" : "decision tree",
    backend: "TypeScript",
    metric: multiclass ? "accuracy" : "auc",
  };
}

function bootstrap(n: number, rand: () => number): number[] {
  return Array.from({ length: n }, () => Math.floor(rand() * n));
}

export function fitForest(
  xTrain: number[][],
  yTrain: number[],
  xTest: number[][],
  yTest: number[],
  trees: number,
  maxDepth: number,
  maxFeatures: number,
  seed = 1,
  bagging = false,
  multiclass = false,
): FitResult {
  const rand = rng(seed);
  const classes = multiclass ? classCount(yTrain) : 2;
  const forest: Node[] = [];
  for (let t = 0; t < trees; t++) {
    const sample = bootstrap(xTrain.length, rand);
    const xs = sample.map((i) => xTrain[i]);
    const ys = sample.map((i) => yTrain[i]);
    forest.push(buildTree(xs, ys, xs.map((_, i) => i), 0, maxDepth, bagging ? (xTrain[0]?.length ?? 1) : maxFeatures, rand, undefined, classes));
  }
  const predict = (rows: number[][]) => rows.map((row) => {
    if (!multiclass) return forest.reduce((sum, tree) => sum + treeProb(tree, row), 0) / forest.length;
    const votes = Array(classes).fill(0);
    for (const tree of forest) votes[treeLeaf(tree, row).label] += 1;
    let label = 0;
    for (let c = 1; c < classes; c++) if (votes[c] > votes[label]) label = c;
    return label;
  });
  return {
    name: bagging ? `Bagging, ${trees} trees` : `Random forest, ${trees} trees`,
    trainScore: score(yTrain, predict(xTrain), multiclass),
    testScore: score(yTest, predict(xTest), multiclass),
    predict,
    note: bagging
      ? "Live bagging of bootstrap trees. Notebook 200-tree test AUC 0.758."
      : `Live forest, max_features ${maxFeatures}. ${multiclass ? "Multiclass majority vote; score is accuracy." : "Notebook 300-tree test AUC 0.765, OOB accuracy 0.816."}`,
    algorithm: bagging ? "bagged trees" : "random forest",
    backend: "TypeScript",
    metric: multiclass ? "accuracy" : "auc",
  };
}

function buildWeightedStump(x: number[][], y: number[], weights: number[]): Node {
  const n = y.length;
  const d = x[0]?.length ?? 0;
  let total = 0;
  let pos = 0;
  for (let i = 0; i < n; i++) {
    total += weights[i];
    if (y[i] === 1) pos += weights[i];
  }
  const parentProb = total ? pos / total : 0;
  const parentLabel = parentProb >= 0.5 ? 1 : 0;
  const parentImpurity = 1 - parentProb * parentProb - (1 - parentProb) * (1 - parentProb);
  let bestGain = 0;
  let bestFeature = -1;
  let bestThreshold = 0;
  for (let feature = 0; feature < d; feature++) {
    const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => x[a][feature] - x[b][feature] || a - b);
    let leftMass = 0;
    let leftPos = 0;
    for (let k = 0; k < n - 1; k++) {
      const i = order[k];
      leftMass += weights[i];
      if (y[i] === 1) leftPos += weights[i];
      if (x[order[k]][feature] === x[order[k + 1]][feature]) continue;
      const rightMass = total - leftMass;
      if (leftMass <= 0 || rightMass <= 0) continue;
      const leftProb = leftPos / leftMass;
      const rightProb = (pos - leftPos) / rightMass;
      const leftImp = 1 - leftProb * leftProb - (1 - leftProb) * (1 - leftProb);
      const rightImp = 1 - rightProb * rightProb - (1 - rightProb) * (1 - rightProb);
      const gain = parentImpurity - (leftMass * leftImp + rightMass * rightImp) / total;
      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = feature;
        bestThreshold = (x[order[k]][feature] + x[order[k + 1]][feature]) / 2;
      }
    }
  }
  if (bestFeature < 0) return { feature: -1, threshold: 0, prob: parentProb, label: parentLabel };
  let leftMass = 0;
  let leftPos = 0;
  let rightMass = 0;
  let rightPos = 0;
  for (let i = 0; i < n; i++) {
    if (x[i][bestFeature] <= bestThreshold) {
      leftMass += weights[i];
      if (y[i] === 1) leftPos += weights[i];
    } else {
      rightMass += weights[i];
      if (y[i] === 1) rightPos += weights[i];
    }
  }
  const leftProb = leftMass ? leftPos / leftMass : 0;
  const rightProb = rightMass ? rightPos / rightMass : 0;
  return {
    feature: bestFeature,
    threshold: bestThreshold,
    prob: parentProb,
    label: parentLabel,
    left: { feature: -1, threshold: 0, prob: leftProb, label: leftProb >= 0.5 ? 1 : 0 },
    right: { feature: -1, threshold: 0, prob: rightProb, label: rightProb >= 0.5 ? 1 : 0 },
  };
}

export function fitAdaBoost(xTrain: number[][], yTrain: number[], xTest: number[][], yTest: number[], rounds: number, seed = 1): FitResult {
  void seed;
  const weights = Array(xTrain.length).fill(1 / xTrain.length);
  const stumps: { tree: Node; alpha: number }[] = [];
  let stopped = "";
  for (let r = 0; r < rounds; r++) {
    const tree = buildWeightedStump(xTrain, yTrain, weights);
    let err = 0;
    const miss: boolean[] = [];
    for (let i = 0; i < xTrain.length; i++) {
      const pred = treeLeaf(tree, xTrain[i]).label;
      const wrong = pred !== yTrain[i];
      miss.push(wrong);
      if (wrong) err += weights[i];
    }
    if (err <= 1e-12) {
      stumps.push({ tree, alpha: 1 });
      stopped = "perfect stump";
      break;
    }
    if (err >= 0.5) {
      stopped = "stump no better than chance";
      break;
    }
    const alpha = Math.log((1 - err) / err);
    stumps.push({ tree, alpha });
    let sum = 0;
    for (let i = 0; i < weights.length; i++) {
      // sklearn SAMME: only misclassified rows are multiplied by exp(alpha), then renormalise.
      if (miss[i]) weights[i] *= Math.exp(alpha);
      sum += weights[i];
    }
    for (let i = 0; i < weights.length; i++) weights[i] /= sum || 1;
  }
  const predict = (rows: number[][]) => rows.map((row) => {
    if (!stumps.length) return 0.5;
    let vote = 0;
    let total = 0;
    for (const stump of stumps) {
      vote += stump.alpha * (treeLeaf(stump.tree, row).label === 1 ? 1 : -1);
      total += Math.abs(stump.alpha);
    }
    return 1 / (1 + Math.exp(-2 * vote / (total || 1)));
  });
  return {
    name: `AdaBoost SAMME, ${stumps.length} stumps`,
    trainScore: rocAuc(yTrain, predict(xTrain)),
    testScore: rocAuc(yTest, predict(xTest)),
    predict,
    note: `Binary SAMME, learning rate 1.0. Each stump is fit with the current sample weights. ${stopped ? `Stopped early: ${stopped}.` : ""} Notebook 200-stump test AUC 0.773.`,
    algorithm: "AdaBoost SAMME",
    backend: "TypeScript",
    metric: "auc",
  };
}

export function fitKnn(xTrain: number[][], yTrain: number[], xTest: number[][], yTest: number[], k: number, scaled: boolean, multiclass: boolean): FitResult {
  const scaler = scaled ? fitStandardScaler(xTrain) : null;
  const prep = (row: number[]) => (scaler ? transformStandard(scaler, [row])[0] : row);
  const stored = xTrain.map(prep);
  const predict = (rows: number[][]) => rows.map((row) => {
    const q = prep(row);
    const best: { d: number; y: number }[] = [];
    for (let i = 0; i < stored.length; i++) {
      let dist = 0;
      for (let j = 0; j < q.length; j++) dist += (stored[i][j] - q[j]) ** 2;
      const item = { d: dist, y: yTrain[i] };
      if (best.length < k) best.push(item);
      else {
        let worst = 0;
        for (let b = 1; b < best.length; b++) if (best[b].d > best[worst].d) worst = b;
        if (item.d < best[worst].d) best[worst] = item;
      }
    }
    if (!multiclass) return best.reduce((sum, item) => sum + item.y, 0) / best.length;
    const votes = new Map<number, number>();
    for (const item of best) votes.set(item.y, (votes.get(item.y) ?? 0) + 1);
    let label = best[0]?.y ?? 0;
    for (const [key, count] of votes) if (count > (votes.get(label) ?? 0)) label = key;
    return label;
  });
  return {
    name: `KNN k=${k}${scaled ? ", scaled" : ", unscaled"}`,
    trainScore: score(yTrain, predict(xTrain), multiclass),
    testScore: score(yTest, predict(xTest), multiclass),
    predict,
    note: `Live KNN, requested k=${k}, effective k=${Math.min(k, xTrain.length)}. Scaler fitted on training rows only. Notebook credit: unscaled k=15 test AUC 0.648, scaled 0.738. Digits k=5 accuracy 0.952.`,
    algorithm: scaled ? "KNN, standardised Euclidean" : "KNN, raw Euclidean",
    backend: "TypeScript",
    metric: multiclass ? "accuracy" : "auc",
  };
}

export interface StackFit extends FitResult {
  method: "oof-logistic";
  folds: number;
  baseModels: string[];
  metaCoef: number[];
  oof: number[][];
}

function foldIds(y: number[], folds: number, seed: number): number[] {
  const ids = Array(y.length).fill(0);
  const groups = new Map<number, number[]>();
  y.forEach((label, i) => {
    const list = groups.get(label) ?? [];
    list.push(i);
    groups.set(label, list);
  });
  const rand = rng(seed);
  for (const list of groups.values()) {
    for (let i = list.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [list[i], list[j]] = [list[j], list[i]];
    }
    list.forEach((row, i) => {
      ids[row] = i % folds;
    });
  }
  return ids;
}

function fitMeta(features: number[][], y: number[]): { coef: number[]; intercept: number; predict: (rows: number[][]) => number[] } {
  const d = features[0]?.length ?? 0;
  const coef = Array(d).fill(0);
  let intercept = 0;
  for (let step = 0; step < 400; step++) {
    const grad = Array(d).fill(0);
    let gb = 0;
    for (let i = 0; i < features.length; i++) {
      let z = intercept;
      for (let j = 0; j < d; j++) z += coef[j] * features[i][j];
      const p = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
      const err = p - y[i];
      gb += err;
      for (let j = 0; j < d; j++) grad[j] += err * features[i][j];
    }
    intercept -= (0.2 * gb) / features.length;
    for (let j = 0; j < d; j++) coef[j] -= (0.2 * grad[j]) / features.length;
  }
  return {
    coef,
    intercept,
    predict: (rows) => rows.map((row) => {
      let z = intercept;
      for (let j = 0; j < d; j++) z += coef[j] * row[j];
      return 1 / (1 + Math.exp(-z));
    }),
  };
}

export function fitStacking(xTrain: number[][], yTrain: number[], xTest: number[][], yTest: number[], folds = 5): StackFit {
  const ids = foldIds(yTrain, folds, 1);
  const oof = xTrain.map(() => [0, 0, 0, 0]);
  const sqrt = Math.max(1, Math.round(Math.sqrt(xTrain[0]?.length ?? 1)));
  for (let fold = 0; fold < folds; fold++) {
    const trainIdx = ids.map((id, i) => (id === fold ? -1 : i)).filter((i) => i >= 0);
    const valIdx = ids.map((id, i) => (id === fold ? i : -1)).filter((i) => i >= 0);
    const xFit = trainIdx.map((i) => xTrain[i]);
    const yFit = trainIdx.map((i) => yTrain[i]);
    const xVal = valIdx.map((i) => xTrain[i]);
    const yVal = valIdx.map((i) => yTrain[i]);
    const bases = [
      fitForest(xFit, yFit, xVal, yVal, 15, 8, sqrt, 1 + fold, false),
      fitTree(xFit, yFit, xVal, yVal, 3, 1 + fold),
      fitLogistic(xFit, yFit, xVal, yVal),
      fitKnn(xFit, yFit, xVal, yVal, Math.min(51, Math.max(1, xFit.length - 1)), true, false),
    ];
    valIdx.forEach((row, j) => {
      oof[row] = bases.map((base) => base.predict([xVal[j]])[0]);
    });
  }
  const meta = fitMeta(oof, yTrain);
  const refit = [
    fitForest(xTrain, yTrain, xTest, yTest, 15, 8, sqrt, 1, false),
    fitTree(xTrain, yTrain, xTest, yTest, 3, 1),
    fitLogistic(xTrain, yTrain, xTest, yTest),
    fitKnn(xTrain, yTrain, xTest, yTest, Math.min(51, Math.max(1, xTrain.length - 1)), true, false),
  ];
  const predict = (rows: number[][]) => {
    const cols = refit.map((base) => base.predict(rows));
    return meta.predict(rows.map((_, i) => cols.map((col) => col[i])));
  };
  return {
    name: "Live stacking, 5-fold out-of-fold logistic meta-model",
    method: "oof-logistic",
    folds,
    baseModels: ["forest", "depth-3 tree, not XGBoost", "logistic", "KNN k=51"],
    metaCoef: meta.coef,
    oof,
    trainScore: rocAuc(yTrain, meta.predict(oof)),
    testScore: rocAuc(yTest, predict(xTest)),
    predict,
    note: "Live sample stacking with 5-fold out-of-fold probabilities and a logistic meta-model. Members are a forest, a depth-3 tree, logistic regression, and KNN k=51. This is not the notebook RF/XGBoost/LR/KNN stack. Notebook stacking test AUC is 0.782.",
    algorithm: "OOF stacking: forest + depth-3 tree + logistic + KNN",
    backend: "TypeScript",
    metric: "auc",
  };
}

export function chooseKByCv(x: number[][], y: number[], ks: number[], folds = 5, scaled = true): { k: number; cvAuc: number; rows: { k: number; cvAuc: number }[] } {
  const ids = foldIds(y, folds, 1);
  const rows = ks.map((k) => {
    const scores: number[] = [];
    for (let fold = 0; fold < folds; fold++) {
      const trainIdx = ids.map((id, i) => (id === fold ? -1 : i)).filter((i) => i >= 0);
      const valIdx = ids.map((id, i) => (id === fold ? i : -1)).filter((i) => i >= 0);
      const fit = fitKnn(trainIdx.map((i) => x[i]), trainIdx.map((i) => y[i]), valIdx.map((i) => x[i]), valIdx.map((i) => y[i]), Math.min(k, trainIdx.length), scaled, false);
      if (fit.testScore !== null) scores.push(fit.testScore);
    }
    return { k, cvAuc: scores.reduce((sum, value) => sum + value, 0) / (scores.length || 1) };
  });
  const best = rows.reduce((winner, row) => (row.cvAuc > winner.cvAuc ? row : winner), rows[0]);
  return { k: best.k, cvAuc: best.cvAuc, rows };
}

export function bankProfit(y: number[], prob: number[], threshold: number, callCost = 8, deposit = 60): number {
  let profit = 0;
  for (let i = 0; i < y.length; i++) {
    if (prob[i] >= threshold) profit += (y[i] === 1 ? deposit : 0) - callCost;
  }
  return profit;
}
