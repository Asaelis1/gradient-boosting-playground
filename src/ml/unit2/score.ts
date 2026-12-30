export interface ScalerDump {
  mean: number[];
  scale: number[];
}

export interface ForestDump {
  trees: { feature: number[]; threshold: number[]; left: number[]; right: number[]; value: number[][] }[];
}

export interface XgbNode {
  split?: string;
  split_condition?: number;
  leaf?: number;
  yes?: number;
  no?: number;
  missing?: number;
  children?: XgbNode[];
  nodeid?: number;
}

export interface ToolModel {
  label: string;
  threshold: number;
  features: string[];
  logit: { scaler: ScalerDump; coef: number[]; intercept: number };
  forest: ForestDump;
  knn: { scaler: ScalerDump; k: number; x: number[][]; y: number[] };
  meta: { coef: number[]; intercept: number };
  memberOrder: string[];
  xgb?: { trees: XgbNode[]; baseMargin: number };
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

function scale(row: number[], scaler: ScalerDump): number[] {
  return row.map((v, j) => (v - scaler.mean[j]) / (scaler.scale[j] || 1));
}

function logitProb(row: number[], model: ToolModel["logit"]): number {
  const zrow = scale(row, model.scaler);
  let z = model.intercept;
  for (let j = 0; j < zrow.length; j++) z += model.coef[j] * zrow[j];
  return sigmoid(z);
}

function treeProb(row: number[], tree: ForestDump["trees"][number]): number {
  let node = 0;
  while (tree.left[node] !== -1) {
    node = row[tree.feature[node]] <= tree.threshold[node] ? tree.left[node] : tree.right[node];
  }
  const counts = tree.value[node];
  const total = counts.reduce((sum, v) => sum + v, 0) || 1;
  return (counts[1] ?? 0) / total;
}

function forestProb(row: number[], forest: ForestDump): number {
  let sum = 0;
  for (const tree of forest.trees) sum += treeProb(row, tree);
  return sum / (forest.trees.length || 1);
}

function knnProb(row: number[], model: ToolModel["knn"]): number {
  const q = scale(row, model.scaler);
  const best: { d: number; y: number }[] = [];
  for (let i = 0; i < model.x.length; i++) {
    let d = 0;
    const stored = model.x[i];
    for (let j = 0; j < q.length; j++) d += (stored[j] - q[j]) ** 2;
    const item = { d, y: model.y[i] };
    if (best.length < model.k) best.push(item);
    else {
      let worst = 0;
      for (let b = 1; b < best.length; b++) if (best[b].d > best[worst].d) worst = b;
      if (item.d < best[worst].d) best[worst] = item;
    }
  }
  return best.reduce((sum, item) => sum + item.y, 0) / (best.length || 1);
}

function findNode(node: XgbNode, id: number): XgbNode | null {
  if (node.nodeid === id) return node;
  for (const child of node.children ?? []) {
    const found = findNode(child, id);
    if (found) return found;
  }
  return null;
}

function xgbProb(row: number[], model: ToolModel): number {
  if (!model.xgb) return 0.5;
  const index = new Map(model.features.map((name, i) => [name, i]));
  let margin = model.xgb.baseMargin ?? 0;
  for (const tree of model.xgb.trees) {
    let node: XgbNode | null = tree;
    while (node && node.leaf === undefined) {
      const current: XgbNode = node;
      const feature: number = index.get(current.split ?? "") ?? 0;
      const goYes: boolean = row[feature] < (current.split_condition ?? 0);
      const nextId: number | undefined = goYes ? current.yes : current.no;
      node = nextId === undefined ? null : findNode(tree, nextId);
    }
    margin += node?.leaf ?? 0;
  }
  return sigmoid(margin);
}

export function scoreToolModel(row: number[], model: ToolModel): number {
  const parts: Record<string, number> = {
    rf: forestProb(row, model.forest),
    logreg: logitProb(row, model.logit),
    knn: knnProb(row, model.knn),
    xgb: xgbProb(row, model),
  };
  let z = model.meta.intercept;
  model.memberOrder.forEach((name, i) => {
    z += (model.meta.coef[i] ?? 0) * (parts[name] ?? 0);
  });
  return sigmoid(z);
}
