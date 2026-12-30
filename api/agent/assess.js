import { readFileSync, existsSync } from "node:fs";
import { join } from "node:path";

const hits = new Map();
const WINDOW_MS = 60_000;
const LIMIT = 20;

const PAYS = {
  credit_limit: 200000, sex: "female", education: "university", marriage: "single", age: 34,
  months_late: [-1, -1, -1, -1, -1, -1],
  bill_amounts: [12000, 9500, 11000, 8000, 10500, 9000],
  paid_amounts: [12000, 9500, 11000, 8000, 10500, 9000],
};
const BEHIND = {
  credit_limit: 200000, sex: "female", education: "university", marriage: "single", age: 34,
  months_late: [2, 2, 1, 0, 0, 0],
  bill_amounts: [180000, 175000, 168000, 150000, 140000, 120000],
  paid_amounts: [2000, 2000, 5000, 6000, 8000, 10000],
};

function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "content-type": "application/json", "cache-control": "no-store" },
  });
}

function clientKey(request) {
  return request.headers.get("x-forwarded-for")?.split(",")[0]?.trim() || "local";
}

function limited(request) {
  const key = clientKey(request);
  const now = Date.now();
  const recent = (hits.get(key) ?? []).filter((t) => now - t < WINDOW_MS);
  if (recent.length >= LIMIT) return true;
  recent.push(now);
  hits.set(key, recent);
  return false;
}

function validate(raw) {
  const errors = [];
  if (!raw || typeof raw !== "object") return { errors: ["Application must be an object"] };
  const credit = Number(raw.credit_limit);
  if (!Number.isFinite(credit) || credit <= 0) errors.push("credit_limit must be a number greater than 0");
  if (!["male", "female"].includes(raw.sex)) errors.push("sex must be male or female");
  if (!["graduate school", "university", "high school", "other"].includes(raw.education)) errors.push("education is not one of the allowed values");
  if (!["married", "single", "other"].includes(raw.marriage)) errors.push("marriage is not one of the allowed values");
  const age = Number(raw.age);
  if (!Number.isInteger(age) || age < 18 || age > 100) errors.push("age must be an integer from 18 to 100");
  if (!Array.isArray(raw.months_late) || raw.months_late.length !== 6) errors.push("months_late must contain exactly 6 integers");
  else if (raw.months_late.some((v) => !Number.isInteger(v) || v < -2 || v > 8)) errors.push("each months_late value must be an integer from -2 to 8");
  for (const key of ["bill_amounts", "paid_amounts"]) {
    if (!Array.isArray(raw[key]) || raw[key].length !== 6) errors.push(`${key} must contain exactly 6 numbers`);
    else if (raw[key].some((v) => typeof v !== "number" || !Number.isFinite(v))) errors.push(`${key} must contain finite numbers`);
  }
  if (errors.length) return { errors };
  return {
    value: {
      credit_limit: credit,
      sex: raw.sex,
      education: raw.education,
      marriage: raw.marriage,
      age,
      months_late: raw.months_late,
      bill_amounts: raw.bill_amounts,
      paid_amounts: raw.paid_amounts,
    },
  };
}

function encode(app) {
  const sex = app.sex === "male" ? 1 : 2;
  const education = { "graduate school": 1, university: 2, "high school": 3, other: 4 }[app.education];
  const marriage = { married: 1, single: 2, other: 3 }[app.marriage];
  return [app.credit_limit, sex, education, marriage, app.age, ...app.months_late, ...app.bill_amounts, ...app.paid_amounts];
}

function same(a, b) {
  return JSON.stringify(encode(a)) === JSON.stringify(encode(b));
}

let modelCache = null;
function loadModel() {
  if (modelCache) return modelCache;
  const candidates = [
    join(process.cwd(), "public/data/unit2-tool-model.json"),
    join(process.cwd(), "dist/data/unit2-tool-model.json"),
  ];
  const path = candidates.find((item) => existsSync(item));
  if (!path) return null;
  modelCache = JSON.parse(readFileSync(path, "utf8"));
  return modelCache;
}

function sigmoid(z) {
  return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
}

function scale(row, scaler) {
  return row.map((v, j) => (v - scaler.mean[j]) / (scaler.scale[j] || 1));
}

function scoreModel(row, model) {
  const zrow = scale(row, model.logit.scaler);
  let logit = model.logit.intercept;
  for (let j = 0; j < zrow.length; j++) logit += model.logit.coef[j] * zrow[j];
  const logreg = sigmoid(logit);

  let forest = 0;
  for (const tree of model.forest.trees) {
    let node = 0;
    while (tree.left[node] !== -1) node = row[tree.feature[node]] <= tree.threshold[node] ? tree.left[node] : tree.right[node];
    const counts = tree.value[node];
    const total = counts.reduce((sum, v) => sum + v, 0) || 1;
    forest += (counts[1] ?? 0) / total;
  }
  forest /= model.forest.trees.length || 1;

  const q = scale(row, model.knn.scaler);
  const best = [];
  for (let i = 0; i < model.knn.x.length; i++) {
    let d = 0;
    const stored = model.knn.x[i];
    for (let j = 0; j < q.length; j++) d += (stored[j] - q[j]) ** 2;
    const item = { d, y: model.knn.y[i] };
    if (best.length < model.knn.k) best.push(item);
    else {
      let worst = 0;
      for (let b = 1; b < best.length; b++) if (best[b].d > best[worst].d) worst = b;
      if (item.d < best[worst].d) best[worst] = item;
    }
  }
  const knn = best.reduce((sum, item) => sum + item.y, 0) / (best.length || 1);

  const index = new Map(model.features.map((name, i) => [name, i]));
  const findNode = (node, id) => {
    if (node.nodeid === id) return node;
    for (const child of node.children ?? []) {
      const found = findNode(child, id);
      if (found) return found;
    }
    return null;
  };
  let margin = model.xgb?.baseMargin ?? 0;
  for (const tree of model.xgb?.trees ?? []) {
    let node = tree;
    while (node && node.leaf === undefined) {
      const feature = index.get(node.split) ?? 0;
      const nextId = row[feature] < node.split_condition ? node.yes : node.no;
      node = findNode(tree, nextId);
    }
    margin += node?.leaf ?? 0;
  }
  const xgb = sigmoid(margin);

  const parts = { rf: forest, xgb, logreg, knn };
  let z = model.meta.intercept;
  model.memberOrder.forEach((name, i) => {
    z += (model.meta.coef[i] ?? 0) * (parts[name] ?? 0);
  });
  return sigmoid(z);
}

function decide(probability, source, modelName) {
  const threshold = 0.1;
  return {
    probability_of_default: Number(probability.toFixed(3)),
    decision: probability >= threshold ? "refuse" : "approve",
    threshold,
    model: modelName,
    source,
    top_factors: [
      { feature: "PAY_1", note: "global forest permutation ranking, not a per-applicant explanation" },
      { feature: "LIMIT_BAL", note: "training median 140000" },
      { feature: "PAY_2", note: "training median 0" },
    ],
  };
}

function scoreApplication(app) {
  if (same(app, PAYS)) return decide(0.087, "notebook stacking score for this saved example", "Stacking");
  if (same(app, BEHIND)) return decide(0.682, "notebook stacking score for this saved example", "Stacking");
  const model = loadModel();
  if (!model) return { error: "Scoring model is not available" };
  const probability = scoreModel(encode(app), model);
  return decide(probability, model.label, "Site stacking rerun");
}

async function liveToolCall(sentence) {
  const key = process.env.OPENAI_API_KEY?.trim();
  if (!key) {
    const behind = /late|behind|minimum|2-10k|150-180/i.test(sentence);
    const application = behind ? BEHIND : PAYS;
    return {
      mode: "scripted",
      note: "Scripted demo. OPENAI_API_KEY is not set, so no language model was called. The filled values are the notebook examples, not facts extracted from the sentence.",
      tool: "assess_credit_risk",
      arguments: application,
      result: scoreApplication(application),
    };
  }
  const response = await fetch("https://api.openai.com/v1/chat/completions", {
    method: "POST",
    headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
    body: JSON.stringify({
      model: process.env.OPENAI_MODEL || "gpt-4o-mini",
      temperature: 0,
      messages: [
        { role: "system", content: "Fill the assess_credit_risk tool from the officer sentence. Do not invent a probability or a threshold. If a six-month value is missing, choose a plausible number and the tool result will show the filled arguments." },
        { role: "user", content: sentence.slice(0, 2000) },
      ],
      tool_choice: { type: "function", function: { name: "assess_credit_risk" } },
      tools: [{
        type: "function",
        function: {
          name: "assess_credit_risk",
          description: "Score one credit-card application. The tool applies the frozen threshold.",
          parameters: {
            type: "object",
            additionalProperties: false,
            required: ["credit_limit", "sex", "education", "marriage", "age", "months_late", "bill_amounts", "paid_amounts"],
            properties: {
              credit_limit: { type: "number" },
              sex: { type: "string", enum: ["male", "female"] },
              education: { type: "string", enum: ["graduate school", "university", "high school", "other"] },
              marriage: { type: "string", enum: ["married", "single", "other"] },
              age: { type: "integer" },
              months_late: { type: "array", items: { type: "integer" } },
              bill_amounts: { type: "array", items: { type: "number" } },
              paid_amounts: { type: "array", items: { type: "number" } },
            },
          },
        },
      }],
    }),
  });
  if (!response.ok) return { mode: "live", error: `Language model request failed (${response.status})` };
  const body = await response.json();
  const call = body.choices?.[0]?.message?.tool_calls?.[0];
  if (!call) return { mode: "live", error: "The language model did not call the tool" };
  let args;
  try {
    args = JSON.parse(call.function.arguments);
  } catch {
    return { mode: "live", error: "The tool arguments were not valid JSON" };
  }
  const checked = validate(args);
  if (checked.errors) return { mode: "live", tool: "assess_credit_risk", arguments: args, errors: checked.errors };
  return { mode: "live", tool: "assess_credit_risk", arguments: checked.value, result: scoreApplication(checked.value) };
}

export async function POST(request) {
  if (limited(request)) return json({ error: "Too many requests. Try again in a minute." }, 429);
  let body;
  try {
    body = await request.json();
  } catch {
    return json({ error: "Body must be JSON" }, 400);
  }
  if (body?.live) {
    const sentence = typeof body.sentence === "string" ? body.sentence : "";
    if (!sentence.trim()) return json({ error: "sentence is required" }, 400);
    return json(await liveToolCall(sentence));
  }
  const checked = validate(body?.application ?? body);
  if (checked.errors) return json({ error: "ValidationError", errors: checked.errors }, 400);
  const result = scoreApplication(checked.value);
  if (result.error) return json(result, 503);
  return json({ tool: "assess_credit_risk", arguments: checked.value, result });
}

export async function GET() {
  return json({ ok: true, liveModel: Boolean(process.env.OPENAI_API_KEY?.trim()) });
}
