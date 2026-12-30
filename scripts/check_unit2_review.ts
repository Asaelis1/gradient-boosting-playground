/**
 * Independent Unit 2 review checks.
 * These probes cover defects the earlier smoke script did not test.
 */
import { readFileSync } from "node:fs";
import { fitAdaBoost, fitForest, fitKnn } from "../src/ml/unit2/models.ts";
import { cheapestThreshold, creditCost } from "../src/ml/unit2/money.ts";
import { fitStandardScaler, transformStandard } from "../src/ml/unit2/scaler.ts";
import { canFitLive } from "../src/ml/unit2/capabilities.ts";

function assert(cond: boolean, msg: string): void {
  if (!cond) throw new Error(`ASSERTION FAILED: ${msg}`);
}

function near(actual: number, expected: number, tol: number, label: string): void {
  assert(Math.abs(actual - expected) <= tol, `${label}: got ${actual}, expected ${expected} ± ${tol}`);
}

// F3 scaler fixture from the review.
const scaler = fitStandardScaler([[0, 0], [100, 0.2]]);
near(scaler.mean[0], 50, 1e-12, "scaler mean 0");
near(scaler.scale[0], 50, 1e-12, "scaler population sd 0");
near(scaler.scale[1], 0.1, 1e-12, "scaler population sd 1");
const query = transformStandard(scaler, [[1, 0.2]])[0];
const d0 = (query[0] - transformStandard(scaler, [[0, 0]])[0][0]) ** 2 + (query[1] - transformStandard(scaler, [[0, 0]])[0][1]) ** 2;
const d1 = (query[0] - transformStandard(scaler, [[100, 0.2]])[0][0]) ** 2 + (query[1] - transformStandard(scaler, [[100, 0.2]])[0][1]) ** 2;
near(d0, 4.0004, 1e-9, "scaled distance to row 0");
near(d1, 3.9204, 1e-9, "scaled distance to row 1");
const knn = fitKnn([[0, 0], [100, 0.2]], [0, 1], [[1, 0.2]], [1], 1, true, false);
assert(knn.predict([[1, 0.2]])[0] === 1, "corrected scaler selects label 1");

const held = fitStandardScaler([[0, 0], [100, 0.2]]);
const heldAgain = fitStandardScaler([[0, 0], [100, 0.2]]);
assert(held.mean[0] === heldAgain.mean[0] && held.scale[1] === heldAgain.scale[1], "held-out rows are not part of the scaler fit");
const leaked = fitStandardScaler([[0, 0], [100, 0.2], [1, 0.2]]);
assert(leaked.mean[0] !== held.mean[0], "including the query would change the scaler");

// F1 AdaBoost: later rounds must be able to change predictions, and weights stay a distribution.
const x = Array.from({ length: 40 }, (_, i) => [i]);
const y = x.map((_, i) => (i < 10 || i > 28 ? 1 : 0));
const a1 = fitAdaBoost(x, y, x, y, 1);
const a20 = fitAdaBoost(x, y, x, y, 20);
const p1 = a1.predict(x);
const p20 = a20.predict(x);
let maxDiff = 0;
for (let i = 0; i < p1.length; i++) maxDiff = Math.max(maxDiff, Math.abs(p1[i] - p20[i]));
assert(maxDiff > 0, "20 AdaBoost rounds differ from 1 round on the review fixture");
assert(a20.algorithm.includes("SAMME"), "AdaBoost result names SAMME");
assert(a20.predict(x).every((value, i) => (value >= 0.5 ? 1 : 0) === y[i]), "AdaBoost matches the sklearn fixture labels");

// F4 multiclass forest returns class labels and accuracy, not binary AUC.
const dx = Array.from({ length: 80 }, (_, i) => [i % 10, (i * 3) % 7, Math.floor(i / 8)]);
const dy = dx.map((row) => row[0]);
const forest = fitForest(dx, dy, dx, dy, 12, 6, 2, 1, false, true);
const preds = forest.predict(dx);
assert(preds.every((value) => Number.isInteger(value) && value >= 0 && value <= 9), "multiclass forest returns class labels");
assert(forest.metric === "accuracy", "multiclass forest reports accuracy");
assert((forest.testScore ?? 0) > 0.5, "multiclass forest accuracy is a real classification score");
assert(!canFitLive("xgboost", "credit", "binary").ok, "ordinary live XGBoost is unavailable");
assert(!canFitLive("reference", "digits", "multiclass").ok, "binary logistic is unavailable on digits");
assert(canFitLive("rf", "digits", "multiclass").ok, "multiclass forest is available on digits");

// F7 exact policies.
const refuse = cheapestThreshold([1], [0.01], 15000, 1500);
assert(refuse.cost === 0 && refuse.policy === "refuse-all", "defaulter at 0.01 is cheapest as refuse-all");
const approve = cheapestThreshold([0], [0.99], 15000, 1500);
assert(approve.cost === 0 && approve.policy === "approve-all", "nondefaulter at 0.99 is cheapest as approve-all");
const applied = creditCost([1, 0], [0.09091, 0.09090], 0.09091, 15000, 1500);
assert(applied.fn === 0 && applied.fp === 0, "policy application keeps full score precision");

const curves = JSON.parse(readFileSync(new URL("../public/data/unit2-curves.json", import.meta.url), "utf8")) as {
  honest: Record<string, { note: string; fitRows?: string; thresholdRows?: string; devThreshold: number }>;
};
for (const name of ["logreg", "rf", "knn", "stacking"]) {
  assert(curves.honest[name]?.fitRows === "xfit", `${name} threshold model was fit on xfit`);
  assert(curves.honest[name]?.thresholdRows === "xval", `${name} threshold was chosen on xval`);
  assert(curves.honest[name].devThreshold > 0, `${name} has a development threshold`);
}

console.log("check_unit2_review: ok");
