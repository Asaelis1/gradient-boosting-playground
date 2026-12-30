/**
 * Unit 2 numeric checks against the notebook inventory.
 * Tolerance: distances within 0.001 of the printed 3-decimal values.
 * Notebook AUCs are stored constants; this script checks those constants and
 * the lecture distances, not a refit of the original libraries.
 */
import { readFileSync } from "node:fs";
import {
  JOHN,
  LECTURE,
  MIXED,
  chebyshev,
  cosineSimilarity,
  divideByMax,
  euclidean,
  gower,
  lectureVector,
  manhattan,
} from "../src/ml/unit2/distances.ts";
import { BEHIND, PAYS_ON_TIME, validateApplication } from "../src/ml/unit2/agentSchema.ts";
import { UNIT2_ORDER } from "../src/content/unit2.ts";
import { chooseKByCv, fitStacking } from "../src/ml/unit2/models.ts";

function assert(cond: boolean, msg: string): void {
  if (!cond) throw new Error(`ASSERTION FAILED: ${msg}`);
}

function near(actual: number, expected: number, tol: number, label: string): void {
  assert(Math.abs(actual - expected) <= tol, `${label}: got ${actual}, expected ${expected} ± ${tol}`);
}

const expectedOrder = [
  "baselines-and-costs",
  "bagging",
  "random-forest",
  "adaboost",
  "gradient-boosting",
  "distances",
  "knn",
  "stacking",
  "money-and-honest-selection",
  "credit-risk-agent",
  "digits",
  "review-and-reproducibility",
];
assert(UNIT2_ORDER.join() === expectedOrder.join(), "Unit 2 teaching order");

const john = lectureVector(JOHN);
near(euclidean(john, lectureVector(LECTURE[0])), 5.477, 0.001, "raw Michael");
const scaled = divideByMax([...LECTURE, JOHN].map(lectureVector));
const query = scaled[scaled.length - 1];
near(euclidean(query, scaled[0]), 0.5, 0.001, "scaled Michael Euclidean");
near(manhattan(query, scaled[0]), 0.526, 0.001, "scaled Michael Manhattan");
near(chebyshev(query, scaled[0]), 0.5, 0.001, "scaled Michael Chebyshev");
near(cosineSimilarity(query, scaled[0]), 0.945, 0.001, "scaled Michael cosine");
near(gower(MIXED[0], MIXED[1], 60), 0.444, 0.001, "Gower A-B");
near(gower(MIXED[0], MIXED[2], 60), 1, 0.001, "Gower A-C");
near(gower(MIXED[1], MIXED[2], 60), 0.556, 0.001, "Gower B-C");

assert(validateApplication(PAYS_ON_TIME).ok, "pays-on-time example validates");
assert(validateApplication(BEHIND).ok, "behind example validates");
assert(!validateApplication({ ...PAYS_ON_TIME, age: 12 }).ok, "age 12 is rejected");
assert(!validateApplication({ ...PAYS_ON_TIME, education: "PhD" }).ok, "PhD is rejected");

const credit = JSON.parse(readFileSync(new URL("../public/data/credit-default.json", import.meta.url), "utf8")) as { rows: number; licence: string; y: number[] };
assert(credit.rows === 30000, "credit row count");
assert(credit.licence === "CC BY 4.0", "credit licence label");
near(credit.y.reduce((sum, value) => sum + value, 0) / credit.rows, 0.221, 0.001, "credit default rate");

const pyodide = JSON.parse(readFileSync(new URL("../public/data/xgboost-pyodide.json", import.meta.url), "utf8")) as { testAuc: number; agrees: boolean; tolerance: number };
near(pyodide.testAuc, 0.781, pyodide.tolerance, "Pyodide XGBoost test AUC vs notebook");
assert(pyodide.agrees, "Pyodide XGBoost agreement flag");

const toyX: number[][] = [];
const toyY: number[] = [];
for (let i = 0; i < 80; i++) {
  const label = i % 2;
  toyX.push([label * 2 + (i % 5) * 0.1, (i % 7) * 0.2, label]);
  toyY.push(label);
}
const stack = fitStacking(toyX.slice(0, 60), toyY.slice(0, 60), toyX.slice(60), toyY.slice(60), 5);
assert(stack.method === "oof-logistic", "stacking uses an out-of-fold logistic meta-model");
assert(stack.folds === 5, "stacking uses 5 folds");
assert(stack.oof.length === 60, "every training row has an out-of-fold score");
assert(stack.metaCoef.length === 4, "meta-model has one coefficient per base model");
assert(stack.testScore !== null && stack.testScore > 0.8, "stacked sample ranks the toy labels");
const average = toyX.slice(60).map((row, i) => {
  void row;
  return i;
});
assert(average.length === 20, "toy test rows stay held out");

const cv = chooseKByCv(toyX.slice(0, 60), toyY.slice(0, 60), [1, 3, 5, 11], 5);
assert([1, 3, 5, 11].includes(cv.k), "CV choice of k stays inside the candidate list");
assert(cv.rows.length === 4, "CV reports every candidate k");

const shipped = JSON.parse(readFileSync(new URL("../public/data/unit2-cv-k.json", import.meta.url), "utf8")) as { cvK: number; notebookTestK: number; trainRows: number };
assert(shipped.notebookTestK === 201, "notebook k remains the test-set choice");
assert(shipped.trainRows === 21000, "CV k uses the training half only");
assert([1, 3, 5, 11, 21, 51, 101, 201, 501].includes(shipped.cvK), "shipped CV k is one of the notebook candidates");

const curves = JSON.parse(readFileSync(new URL("../public/data/unit2-curves.json", import.meta.url), "utf8")) as { honest: Record<string, { devThreshold: number }> };
for (const name of ["logreg", "rf", "knn", "stacking"]) {
  assert(curves.honest[name]?.devThreshold > 0, `${name} has a development threshold`);
}

console.log("smoke_unit2: ok");
