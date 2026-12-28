import {
  CATEGORICAL_FEATURES,
  EDUCATION_ORDER,
  MONTHS,
  NUMERIC_FEATURES,
  type AxisFeature,
  type BankRow,
  type EncodedFeature,
  type EncodedTable,
  type FeatureToggles,
} from "../types";

/**
 * Deterministic pseudo-random value in [0, 1) keyed only by the row index.
 * Uses the splitmix32 finalizer, so it is independent of y and of every real column.
 */
export function noiseValue(i: number): number {
  let x = (Math.imul(i + 1, 0x9e3779b1) ^ 0x5bd1e995) >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b) >>> 0;
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  return x / 4294967296;
}

const CAT_LEVELS: Record<(typeof CATEGORICAL_FEATURES)[number], string[]> = {
  job: [
    "admin.",
    "blue-collar",
    "entrepreneur",
    "housemaid",
    "management",
    "retired",
    "self-employed",
    "services",
    "student",
    "technician",
    "unemployed",
    "unknown",
  ],
  marital: ["divorced", "married", "single"],
  education: ["primary", "secondary", "tertiary", "unknown"],
  contact: ["cellular", "telephone", "unknown"],
  month: [...MONTHS],
  poutcome: ["failure", "other", "success", "unknown"],
  housing: ["no", "yes"],
  loan: ["no", "yes"],
  default: ["no", "yes"],
};

function featurePlan(toggles: FeatureToggles): {
  features: EncodedFeature[];
  getters: Array<(row: BankRow) => number>;
} {
  const features: EncodedFeature[] = [];
  const getters: Array<(row: BankRow) => number> = [];

  const addNumeric = (name: string, group: string, get: (row: BankRow) => number) => {
    features.push({ name, group, kind: "numeric" });
    getters.push(get);
  };
  const addBinary = (name: string, group: string, get: (row: BankRow) => number) => {
    features.push({ name, group, kind: "binary" });
    getters.push(get);
  };

  if (toggles.numeric) {
    for (const col of NUMERIC_FEATURES) {
      addNumeric(col, col, (row) => {
        if (toggles.missingCleanup && col === "pdays" && row.pdays === -1) return Number.NaN;
        return row[col];
      });
    }
    if (toggles.missingCleanup) {
      addBinary("never_contacted", "pdays", (row) => (row.pdays === -1 ? 1 : 0));
    }
  }

  if (toggles.categorical) {
    for (const col of CATEGORICAL_FEATURES) {
      const levels = CAT_LEVELS[col];
      for (const level of levels) {
        if (toggles.missingCleanup && level === "unknown") continue;
        addBinary(`${col}=${level}`, col, (row) => {
          const raw = row[col];
          const value = toggles.missingCleanup && raw === "unknown" ? "missing" : raw;
          return value === level ? 1 : 0;
        });
      }
      if (toggles.missingCleanup && levels.includes("unknown")) {
        addBinary(`${col}=missing`, col, (row) => (row[col] === "unknown" ? 1 : 0));
      }
    }
  }

  if (toggles.year) {
    addNumeric("year", "year", (row) => row.year);
  }
  if (toggles.durationLeak) {
    addNumeric("duration", "duration", (row) => row.duration);
  }
  if (toggles.randomNoise) {
    addNumeric("random_noise", "random_noise", (row) => noiseValue(row.i));
  }

  if (features.length === 0) {
    addNumeric("bias", "bias", () => 1);
  }
  return { features, getters };
}

export function encodeTable(rows: BankRow[], toggles: FeatureToggles): EncodedTable {
  const { features, getters } = featurePlan(toggles);
  const n = rows.length;
  const columns = features.map(() => new Float64Array(n));
  const y = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const row = rows[i];
    y[i] = row.y;
    for (let f = 0; f < features.length; f++) {
      columns[f][i] = getters[f](row);
    }
  }
  return { features, columns, y, n };
}

export function encodeRow(row: BankRow, table: EncodedTable, toggles: FeatureToggles): Float64Array {
  const { getters } = featurePlan(toggles);
  const out = new Float64Array(table.features.length);
  for (let f = 0; f < getters.length; f++) out[f] = getters[f](row);
  return out;
}

export function makeRowEncoder(toggles: FeatureToggles): (row: BankRow, out?: Float64Array) => Float64Array {
  const { getters } = featurePlan(toggles);
  return (row, out) => {
    const dest = out ?? new Float64Array(getters.length);
    for (let f = 0; f < getters.length; f++) dest[f] = getters[f](row);
    return dest;
  };
}

export function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = values.slice().sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}

export function mode(values: string[]): string {
  const counts = new Map<string, number>();
  let best = values[0] ?? "";
  let bestN = 0;
  for (const v of values) {
    const n = (counts.get(v) ?? 0) + 1;
    counts.set(v, n);
    if (n > bestN) {
      best = v;
      bestN = n;
    }
  }
  return best;
}

export function prototypeRow(rows: BankRow[]): BankRow {
  const pickNum = (key: keyof BankRow) => median(rows.map((r) => Number(r[key])));
  const pickCat = (key: keyof BankRow) => mode(rows.map((r) => String(r[key])));
  return {
    i: -1,
    age: Math.round(pickNum("age")),
    job: pickCat("job"),
    marital: pickCat("marital"),
    education: pickCat("education"),
    default: pickCat("default"),
    balance: Math.round(pickNum("balance")),
    housing: pickCat("housing"),
    loan: pickCat("loan"),
    contact: pickCat("contact"),
    day: Math.round(pickNum("day")),
    month: pickCat("month"),
    duration: Math.round(pickNum("duration")),
    campaign: Math.round(pickNum("campaign")),
    pdays: Math.round(pickNum("pdays")),
    previous: Math.round(pickNum("previous")),
    poutcome: pickCat("poutcome"),
    year: Math.round(pickNum("year")),
    y: 0,
  };
}

export function axisValue(row: BankRow, axis: AxisFeature): number {
  if (axis === "education") {
    const idx = EDUCATION_ORDER.indexOf(row.education as (typeof EDUCATION_ORDER)[number]);
    return idx < 0 ? 1 : idx;
  }
  if (axis === "month") {
    const idx = MONTHS.indexOf(row.month as (typeof MONTHS)[number]);
    return idx < 0 ? 0 : idx;
  }
  return Number(row[axis]);
}

export function setAxisValue(row: BankRow, axis: AxisFeature, value: number): BankRow {
  const next = { ...row };
  if (axis === "education") {
    const idx = Math.max(0, Math.min(EDUCATION_ORDER.length - 1, Math.round(value)));
    next.education = EDUCATION_ORDER[idx];
    return next;
  }
  if (axis === "month") {
    const idx = Math.max(0, Math.min(MONTHS.length - 1, Math.round(value)));
    next.month = MONTHS[idx];
    return next;
  }
  (next[axis] as number) = value;
  return next;
}

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const i = (sorted.length - 1) * p;
  const lo = Math.floor(i);
  const hi = Math.min(sorted.length - 1, lo + 1);
  const w = i - lo;
  return sorted[lo] * (1 - w) + sorted[hi] * w;
}

export function axisExtent(rows: BankRow[], axis: AxisFeature): { min: number; max: number } {
  if (axis === "education") return { min: 0, max: 2 };
  if (axis === "month") return { min: 0, max: 11 };
  if (axis === "year") return { min: 2007.8, max: 2010.2 };
  const values = rows.map((row) => axisValue(row, axis)).sort((a, b) => a - b);
  if (values.length === 0) return { min: 0, max: 1 };

  // Heavy-tailed money / count columns otherwise crush every point into one strip.
  const skewed = axis === "balance" || axis === "pdays" || axis === "campaign" || axis === "previous" || axis === "duration";
  let min = skewed ? percentile(values, 0.01) : values[0];
  let max = skewed ? percentile(values, 0.99) : values[values.length - 1];
  if (axis === "pdays") min = Math.min(min, -1);
  if (!Number.isFinite(min) || !Number.isFinite(max) || min === max) {
    return { min: min - 1, max: max + 1 };
  }
  const pad = (max - min) * 0.04;
  return { min: min - pad, max: max + pad };
}

export function formatAxisTick(axis: AxisFeature, value: number): string {
  if (axis === "education") {
    return EDUCATION_ORDER[Math.max(0, Math.min(2, Math.round(value)))] ?? String(value);
  }
  if (axis === "month") {
    return MONTHS[Math.max(0, Math.min(11, Math.round(value)))] ?? String(value);
  }
  if (axis === "balance" || axis === "duration" || axis === "pdays") {
    return Math.round(value).toLocaleString();
  }
  if (axis === "year") return String(Math.round(value));
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
}
