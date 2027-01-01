/**
 * Smoke checks for the Forest to one tree panel.
 * Uses a small synthetic binary table so the script stays fast, then checks
 * the structural invariants the panel reports.
 */
import { countLeaves, runDistillation, treeSignature } from "../src/ml/unit2/forestTree.ts";

function assert(cond: boolean, msg: string): void {
  if (!cond) throw new Error(`ASSERTION FAILED: ${msg}`);
}

const x: number[][] = [];
const y: number[] = [];
for (let i = 0; i < 360; i++) {
  const a = (i % 20) / 20;
  const b = ((i * 7) % 20) / 20;
  x.push([a, b, (i % 5) / 5]);
  y.push(a + 0.4 * b > 0.7 ? 1 : 0);
}

const result = runDistillation({
  x,
  y,
  features: ["a", "b", "c"],
  dataset: "credit",
  multiclass: false,
  seed: 1,
  studentDepth: 4,
  syntheticCount: 80,
  spread: 0.1,
  forestTrees: 12,
  forestDepth: 6,
  boostRounds: 6,
  learningRate: 0.1,
  boostDepth: 2,
  residualTarget: "true",
  calibration: "platt",
});

assert(result.nFit > 0 && result.nVal > 0 && result.nTest > 0, "fit, validation, and test splits are non-empty");
assert(result.depths.length === 7, "depth sweep covers 2 through 8");
assert(result.structureBefore === result.structureAfter, "leaf refit keeps the student splits");
assert(countLeaves(result.student) === result.studentLeaves, "leaf count matches the drawn tree");
assert(treeSignature(result.student).length > 1, "student tree has a readable split signature");
const shallow = result.depths[0];
const deep = result.depths[result.depths.length - 1];
assert(deep.fidelity + 1e-9 >= shallow.fidelity - 0.05, "deeper students do not lose fidelity by a wide margin");
assert((deep.auc ?? 0) + 0.08 >= (shallow.auc ?? 0), "deeper students stay near the shallow student's ranking");
assert(result.rows.some((row) => row.name.startsWith("Boosting from scratch")), "from-scratch boosting is a comparison row");
assert(result.rounds.length === 7, "boosting chart includes round 0 through k");
assert(result.rounds[0].studentAuc !== null && result.rounds[0].scratchAuc !== null, "round 0 reports both boosting starts");
console.log("smoke_forest_tree: ok", {
  forest: result.forestAuc,
  depth2: result.depths[0],
  depth8: result.depths[6],
  rows: result.rows.map((row) => [row.name, row.auc]),
});
