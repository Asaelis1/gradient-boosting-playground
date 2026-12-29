import {
  CATEGORICAL_FEATURES,
  CONTINUOUS_PREPROCESS_FEATURES,
  EDUCATION_ORDER,
  MONTHS,
  type BankRow,
  type ContinuousPreprocessFeature,
  type EncodedFeature,
  type EncodedTable,
  type ExtremeFeatureReport,
  type FeatureToggles,
  type ImputeReport,
  type MaskDemoColumnError,
  type MaskDemoReport,
  type MissingColumnSummary,
  type NumericSummaryStats,
  type PreprocessConfig,
  type PreprocessReport,
} from "../types";
import { noiseValue } from "./features";
import { PYODIDE_VERSION, type SklearnImputerBackend } from "./pyodideImputer";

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

const MONTH_INDEX: Record<string, number> = Object.fromEntries(MONTHS.map((m, i) => [m, i + 1]));
const EDU_INDEX: Record<string, number> = Object.fromEntries(EDUCATION_ORDER.map((e, i) => [e, i + 1]));

export function signedLog(x: number): number {
  if (!Number.isFinite(x)) return NaN;
  return Math.sign(x) * Math.log1p(Math.abs(x));
}

export function quantileSorted(sorted: number[], q: number): number {
  if (sorted.length === 0) return NaN;
  if (sorted.length === 1) return sorted[0];
  const pos = Math.max(0, Math.min(1, q)) * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  const frac = pos - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

export function computeSummaryStats(values: number[]): NumericSummaryStats {
  const finite = values.filter((v) => Number.isFinite(v));
  if (finite.length === 0) {
    return { min: NaN, p01: NaN, median: NaN, p99: NaN, max: NaN, mean: NaN, std: NaN };
  }
  const sorted = finite.slice().sort((a, b) => a - b);
  let sum = 0;
  for (const v of sorted) sum += v;
  const mean = sum / sorted.length;
  let sq = 0;
  for (const v of sorted) {
    const d = v - mean;
    sq += d * d;
  }
  return {
    min: sorted[0],
    p01: quantileSorted(sorted, 0.01),
    median: quantileSorted(sorted, 0.5),
    p99: quantileSorted(sorted, 0.99),
    max: sorted[sorted.length - 1],
    mean,
    std: Math.sqrt(sq / sorted.length),
  };
}

interface FeaturePlan {
  meta: EncodedFeature;
  extract: (row: BankRow, processedNums: Record<ContinuousPreprocessFeature, number>) => number;
}

function buildFeaturePlan(toggles: FeatureToggles, config: PreprocessConfig): FeaturePlan[] {
  const plan: FeaturePlan[] = [];

  if (toggles.numeric) {
    for (const col of CONTINUOUS_PREPROCESS_FEATURES) {
      plan.push({
        meta: { name: col, group: col, kind: "numeric" },
        extract: (_r, nums) => nums[col],
      });
      if (config.addMissingIndicators && config.imputeMode !== "native") {
        plan.push({
          meta: { name: `${col}_was_missing`, group: col, kind: "binary" },
          extract: (r) => (Number.isFinite(r[col]) ? 0 : 1),
        });
      }
    }
    if (toggles.missingCleanup) {
      // Structural sentinel: pdays = -1 means "never contacted", NEVER capped or imputed as elapsed days.
      plan.push({
        meta: { name: "pdays_contacted", group: "pdays", kind: "numeric" },
        extract: (r) => (r.pdays === -1 ? NaN : r.pdays),
      });
      plan.push({
        meta: { name: "pdays_never_contacted", group: "pdays", kind: "binary" },
        extract: (r) => (r.pdays === -1 ? 1 : 0),
      });
    } else {
      plan.push({
        meta: { name: "pdays", group: "pdays", kind: "numeric" },
        extract: (r) => r.pdays,
      });
    }
  }

  if (toggles.year) {
    plan.push({
      meta: { name: "year", group: "year", kind: "numeric" },
      extract: (r) => r.year,
    });
  }

  if (toggles.categorical) {
    plan.push({
      meta: { name: "month_num", group: "month", kind: "numeric" },
      extract: (r) => MONTH_INDEX[r.month] ?? NaN,
    });
    plan.push({
      meta: { name: "education_ord", group: "education", kind: "numeric" },
      extract: (r) => EDU_INDEX[r.education] ?? NaN,
    });
    for (const col of CATEGORICAL_FEATURES) {
      for (const level of CAT_LEVELS[col]) {
        if (col === "housing" || col === "loan" || col === "default") {
          if (level === "no") continue;
          plan.push({
            meta: { name: `${col}=yes`, group: col, kind: "binary" },
            extract: (r) => (r[col] === "yes" ? 1 : 0),
          });
        } else {
          if (toggles.missingCleanup && level === "unknown") continue;
          plan.push({
            meta: { name: `${col}=${level}`, group: col, kind: "binary" },
            extract: (r) => (r[col] === level ? 1 : 0),
          });
        }
      }
      if (toggles.missingCleanup && CAT_LEVELS[col].includes("unknown")) {
        plan.push({
          meta: { name: `${col}_missing`, group: col, kind: "binary" },
          extract: (r) => (r[col] === "unknown" ? 1 : 0),
        });
      }
    }
  }

  if (toggles.durationLeak) {
    plan.push({
      meta: { name: "duration", group: "duration (LEAK)", kind: "numeric" },
      extract: (r) => r.duration,
    });
  }

  if (toggles.randomNoise) {
    plan.push({
      meta: { name: "random_noise", group: "random_noise (demo)", kind: "numeric" },
      extract: (r) => noiseValue(r.i),
    });
  }

  return plan;
}

/**
 * Single reusable fold-local fitted preprocessing pipeline.
 * Fit strictly on training indices; reuse the exact fitted state for validation/test,
 * customer explanations, and both 2D and 3D probability surfaces.
 */
export class FittedPreprocessor {
  readonly version: number;
  readonly toggles: FeatureToggles;
  readonly config: PreprocessConfig;
  readonly report: PreprocessReport;
  readonly features: EncodedFeature[];

  private readonly plan: FeaturePlan[];
  private readonly extremeSet: Set<ContinuousPreprocessFeature>;
  private readonly caps: Map<ContinuousPreprocessFeature, { lower: number; upper: number }>;
  private readonly medians: Map<ContinuousPreprocessFeature, number>;
  private readonly sklearnHandleId: string | null;
  private readonly sklearnBackend?: SklearnImputerBackend;

  constructor(params: {
    version: number;
    toggles: FeatureToggles;
    config: PreprocessConfig;
    report: PreprocessReport;
    plan: FeaturePlan[];
    caps: Map<ContinuousPreprocessFeature, { lower: number; upper: number }>;
    medians: Map<ContinuousPreprocessFeature, number>;
    sklearnHandleId: string | null;
    sklearnBackend?: SklearnImputerBackend;
  }) {
    this.version = params.version;
    this.toggles = params.toggles;
    this.config = params.config;
    this.report = params.report;
    this.plan = params.plan;
    this.features = params.plan.map((p) => p.meta);
    this.extremeSet = new Set(params.config.extremeFeatures);
    this.caps = params.caps;
    this.medians = params.medians;
    this.sklearnHandleId = params.sklearnHandleId;
    this.sklearnBackend = params.sklearnBackend;
  }

  private applyExtreme(col: ContinuousPreprocessFeature, rawVal: number): number {
    if (!Number.isFinite(rawVal)) return NaN;
    if (!this.extremeSet.has(col)) return rawVal;
    if (this.config.extremeMode === "winsorize") {
      const b = this.caps.get(col);
      if (!b) return rawVal;
      return Math.min(b.upper, Math.max(b.lower, rawVal));
    }
    if (this.config.extremeMode === "signed_log") {
      return signedLog(rawVal);
    }
    return rawVal;
  }

  private applyExtremeAndSimpleImpute(row: BankRow): Record<ContinuousPreprocessFeature, number> {
    const out = {} as Record<ContinuousPreprocessFeature, number>;
    for (const col of CONTINUOUS_PREPROCESS_FEATURES) {
      let v = this.applyExtreme(col, row[col]);
      if (!Number.isFinite(v) && this.config.imputeMode === "median") {
        v = this.medians.get(col) ?? 0;
      }
      out[col] = v;
    }
    return out;
  }

  /** Transform a batch of raw rows using the already-fitted preprocessor (no refitting). */
  async transformRows(rows: BankRow[]): Promise<EncodedTable> {
    const n = rows.length;
    const cols = this.plan.map(() => new Float64Array(n));
    const y = new Uint8Array(n);

    // Prepare continuous numeric matrix after extreme-value transform
    const needSklearn =
      this.config.imputeMode === "iterative_sklearn" &&
      this.sklearnHandleId !== null &&
      this.sklearnBackend !== undefined;

    let imputedMatrix: number[][] | null = null;
    if (needSklearn) {
      // Only invoke sklearn transform if at least one row has a missing continuous numeric value
      let anyMissing = false;
      const mat: number[][] = new Array(n);
      for (let i = 0; i < n; i++) {
        const r = rows[i];
        const vec = new Array<number>(CONTINUOUS_PREPROCESS_FEATURES.length);
        for (let c = 0; c < CONTINUOUS_PREPROCESS_FEATURES.length; c++) {
          const col = CONTINUOUS_PREPROCESS_FEATURES[c];
          const v = this.applyExtreme(col, r[col]);
          vec[c] = v;
          if (!Number.isFinite(v)) anyMissing = true;
        }
        mat[i] = vec;
      }
      if (anyMissing) {
        const res = await this.sklearnBackend!.transform(this.sklearnHandleId!, mat);
        imputedMatrix = res.transformed;
      } else {
        imputedMatrix = mat;
      }
    }

    const nums = {} as Record<ContinuousPreprocessFeature, number>;
    for (let i = 0; i < n; i++) {
      const r = rows[i];
      y[i] = r.y;
      if (imputedMatrix) {
        for (let c = 0; c < CONTINUOUS_PREPROCESS_FEATURES.length; c++) {
          nums[CONTINUOUS_PREPROCESS_FEATURES[c]] = imputedMatrix[i][c];
        }
      } else {
        for (const col of CONTINUOUS_PREPROCESS_FEATURES) {
          let v = this.applyExtreme(col, r[col]);
          if (!Number.isFinite(v) && this.config.imputeMode === "median") {
            v = this.medians.get(col) ?? 0;
          }
          nums[col] = v;
        }
      }
      for (let f = 0; f < this.plan.length; f++) {
        cols[f][i] = this.plan[f].extract(r, nums);
      }
    }

    return { features: this.features, columns: cols, y, n };
  }

  /** Fast synchronous single-row transform for complete rows (used in 2D/3D grid & customer math). */
  transformRowSync(row: BankRow, out: Float64Array): void {
    const nums = this.applyExtremeAndSimpleImpute(row);
    for (let f = 0; f < this.plan.length; f++) {
      out[f] = this.plan[f].extract(row, nums);
    }
  }

  dispose(): void {
    if (this.sklearnHandleId && this.sklearnBackend) {
      this.sklearnBackend.dispose(this.sklearnHandleId);
    }
  }
}

/**
 * Fit the unified preprocessing pipeline strictly on trainIdx (never touching test/validation rows or y/duration).
 */
export async function fitPreprocessor(params: {
  rawRows: BankRow[];
  trainIdx: Int32Array;
  testIdx?: Int32Array;
  toggles: FeatureToggles;
  config: PreprocessConfig;
  version: number;
  sklearnBackend?: SklearnImputerBackend;
}): Promise<FittedPreprocessor> {
  const { rawRows, trainIdx, testIdx = new Int32Array(0), toggles, config, version, sklearnBackend } = params;
  const plan = buildFeaturePlan(toggles, config);
  const extremeSet = new Set(config.extremeFeatures);
  const caps = new Map<ContinuousPreprocessFeature, { lower: number; upper: number }>();
  const extremeReports: ExtremeFeatureReport[] = [];

  // 1. Fit extreme-value bounds on trainIdx ONLY
  const loQ = Math.max(0, Math.min(0.49, config.winsorLowerPct / 100));
  const hiQ = Math.max(0.51, Math.min(1, config.winsorUpperPct / 100));

  for (const col of CONTINUOUS_PREPROCESS_FEATURES) {
    if (config.extremeMode === "none" || !extremeSet.has(col)) continue;
    const rawTrainVals: number[] = [];
    for (let k = 0; k < trainIdx.length; k++) {
      const v = rawRows[trainIdx[k]][col];
      if (Number.isFinite(v)) rawTrainVals.push(v);
    }
    const beforeStats = computeSummaryStats(rawTrainVals);
    let lowerBound: number | null = null;
    let upperBound: number | null = null;
    if (config.extremeMode === "winsorize") {
      const sorted = rawTrainVals.slice().sort((a, b) => a - b);
      lowerBound = quantileSorted(sorted, loQ);
      upperBound = quantileSorted(sorted, hiQ);
      caps.set(col, { lower: lowerBound, upper: upperBound });
    }

    const afterVals: number[] = [];
    let cappedLowCount = 0;
    let cappedHighCount = 0;
    let changedCount = 0;
    const examples: { rowId: number; before: number; after: number }[] = [];

    for (let k = 0; k < trainIdx.length; k++) {
      const row = rawRows[trainIdx[k]];
      const rawV = row[col];
      if (!Number.isFinite(rawV)) continue;
      let newV = rawV;
      if (config.extremeMode === "winsorize" && lowerBound !== null && upperBound !== null) {
        if (rawV < lowerBound) {
          newV = lowerBound;
          cappedLowCount++;
        } else if (rawV > upperBound) {
          newV = upperBound;
          cappedHighCount++;
        }
      } else if (config.extremeMode === "signed_log") {
        newV = signedLog(rawV);
      }
      afterVals.push(newV);
      if (newV !== rawV) {
        changedCount++;
        if (examples.length < 5) {
          examples.push({ rowId: row.i, before: rawV, after: newV });
        }
      }
    }

    extremeReports.push({
      feature: col,
      mode: config.extremeMode,
      lowerBound,
      upperBound,
      cappedLowCount,
      cappedHighCount,
      changedCount,
      totalTrain: rawTrainVals.length,
      pctChanged: rawTrainVals.length > 0 ? (changedCount / rawTrainVals.length) * 100 : 0,
      before: beforeStats,
      after: computeSummaryStats(afterVals),
      examples,
    });
  }

  // Helper to apply fitted extreme transform to a single feature value
  const applyExtremeVal = (col: ContinuousPreprocessFeature, rawV: number): number => {
    if (!Number.isFinite(rawV)) return NaN;
    if (!extremeSet.has(col)) return rawV;
    if (config.extremeMode === "winsorize") {
      const b = caps.get(col);
      return b ? Math.min(b.upper, Math.max(b.lower, rawV)) : rawV;
    }
    if (config.extremeMode === "signed_log") return signedLog(rawV);
    return rawV;
  };

  // 2. Inspect genuine missingness on eligible numeric columns vs structural/categorical missingness
  const missingSummaries: MissingColumnSummary[] = [];
  const eligibleWithMissing: string[] = [];
  const medians = new Map<ContinuousPreprocessFeature, number>();
  const warnings: string[] = [];

  for (const col of CONTINUOUS_PREPROCESS_FEATURES) {
    let trainMissing = 0;
    let testMissing = 0;
    const finiteTrain: number[] = [];
    for (let k = 0; k < trainIdx.length; k++) {
      const v = applyExtremeVal(col, rawRows[trainIdx[k]][col]);
      if (Number.isFinite(v)) finiteTrain.push(v);
      else trainMissing++;
    }
    for (let k = 0; k < testIdx.length; k++) {
      const v = applyExtremeVal(col, rawRows[testIdx[k]][col]);
      if (!Number.isFinite(v)) testMissing++;
    }
    if (finiteTrain.length === 0) {
      medians.set(col, 0);
      warnings.push(`Column '${col}' is all-missing in training fold; fallback 0.0.`);
    } else {
      finiteTrain.sort((a, b) => a - b);
      medians.set(col, quantileSorted(finiteTrain, 0.5));
    }
    if (trainMissing > 0 || testMissing > 0) eligibleWithMissing.push(col);
    missingSummaries.push({
      column: col,
      trainMissing,
      testMissing,
      eligible: true,
      note: trainMissing === 0 && testMissing === 0 ? "0 true NaNs" : "Eligible continuous numeric",
    });
  }

  // Structural sentinel: pdays = -1
  let pdaysSentTrain = 0;
  let pdaysSentTest = 0;
  for (let k = 0; k < trainIdx.length; k++) if (rawRows[trainIdx[k]].pdays === -1) pdaysSentTrain++;
  for (let k = 0; k < testIdx.length; k++) if (rawRows[testIdx[k]].pdays === -1) pdaysSentTest++;
  missingSummaries.push({
    column: "pdays (-1 sentinel)",
    trainMissing: pdaysSentTrain,
    testMissing: pdaysSentTest,
    eligible: false,
    note: "Structural ('never contacted'), handled via indicator + native routing — NOT imputed as elapsed days.",
  });

  // Categorical 'unknown' summary
  let catUnkTrain = 0;
  let catUnkTest = 0;
  for (let k = 0; k < trainIdx.length; k++) {
    const r = rawRows[trainIdx[k]];
    if (r.job === "unknown" || r.education === "unknown" || r.contact === "unknown" || r.poutcome === "unknown") catUnkTrain++;
  }
  for (let k = 0; k < testIdx.length; k++) {
    const r = rawRows[testIdx[k]];
    if (r.job === "unknown" || r.education === "unknown" || r.contact === "unknown" || r.poutcome === "unknown") catUnkTest++;
  }
  missingSummaries.push({
    column: "categorical 'unknown' rows",
    trainMissing: catUnkTrain,
    testMissing: catUnkTest,
    eligible: false,
    note: "Categorical level — kept as category/indicator, never passed into numeric regression.",
  });

  if (eligibleWithMissing.length === 0) {
    warnings.push(
      "0 genuinely missing numeric cells in eligible columns (age, balance, day, campaign, previous). pdays = -1 is structural ('never contacted'), not a missing elapsed-day measurement.",
    );
  }

  // 3. Fit chosen imputer on trainIdx ONLY
  const t0 = performance.now();
  let sklearnHandleId: string | null = null;
  let iterations: number | null = null;
  let sklearnVersion: string | undefined;
  let pyodideVersion: string | undefined;
  let runtimeLabel = "Native tree missing-value routing (TypeScript)";
  let filledCellsTrain = 0;
  let filledCellsTest = 0;
  const exampleFilledCells: ImputeReport["exampleFilledCells"] = [];

  if (config.imputeMode === "median") {
    runtimeLabel = "Fold-local numeric median imputer (TypeScript)";
    for (let k = 0; k < trainIdx.length; k++) {
      const r = rawRows[trainIdx[k]];
      for (const col of CONTINUOUS_PREPROCESS_FEATURES) {
        if (!Number.isFinite(r[col])) {
          filledCellsTrain++;
          if (exampleFilledCells.length < 5) {
            exampleFilledCells.push({ rowId: r.i, split: "dev", column: col, imputed: medians.get(col) ?? 0 });
          }
        }
      }
    }
    for (let k = 0; k < testIdx.length; k++) {
      const r = rawRows[testIdx[k]];
      for (const col of CONTINUOUS_PREPROCESS_FEATURES) {
        if (!Number.isFinite(r[col])) {
          filledCellsTest++;
          if (exampleFilledCells.length < 5) {
            exampleFilledCells.push({ rowId: r.i, split: "test", column: col, imputed: medians.get(col) ?? 0 });
          }
        }
      }
    }
  } else if (config.imputeMode === "iterative_sklearn") {
    if (!sklearnBackend) {
      throw new Error("scikit-learn IterativeImputer backend is not initialized.");
    }
    const trainMat: number[][] = new Array(trainIdx.length);
    for (let k = 0; k < trainIdx.length; k++) {
      const r = rawRows[trainIdx[k]];
      trainMat[k] = CONTINUOUS_PREPROCESS_FEATURES.map((col) => applyExtremeVal(col, r[col]));
    }
    const fitRes = await sklearnBackend.fitTransform(trainMat, [...CONTINUOUS_PREPROCESS_FEATURES], {
      maxIter: config.iterMaxIter,
      tol: config.iterTol,
      seed: config.iterSeed,
      initialStrategy: config.iterInitialStrategy,
    });
    sklearnHandleId = fitRes.handleId;
    iterations = fitRes.iterations;
    sklearnVersion = fitRes.sklearnVersion;
    pyodideVersion = fitRes.pyodideVersion;
    runtimeLabel = `scikit-learn ${fitRes.sklearnVersion} IterativeImputer (BayesianRidge) via Pyodide ${fitRes.pyodideVersion}`;
    warnings.push(...fitRes.warnings);

    for (let k = 0; k < trainIdx.length; k++) {
      const r = rawRows[trainIdx[k]];
      for (let c = 0; c < CONTINUOUS_PREPROCESS_FEATURES.length; c++) {
        if (!Number.isFinite(trainMat[k][c])) {
          filledCellsTrain++;
          if (exampleFilledCells.length < 5) {
            exampleFilledCells.push({
              rowId: r.i,
              split: "dev",
              column: CONTINUOUS_PREPROCESS_FEATURES[c],
              imputed: fitRes.transformedTrain[k][c],
            });
          }
        }
      }
    }

    if (testIdx.length > 0 && eligibleWithMissing.length > 0) {
      const testMat: number[][] = new Array(testIdx.length);
      for (let k = 0; k < testIdx.length; k++) {
        const r = rawRows[testIdx[k]];
        testMat[k] = CONTINUOUS_PREPROCESS_FEATURES.map((col) => applyExtremeVal(col, r[col]));
      }
      const trRes = await sklearnBackend.transform(sklearnHandleId, testMat);
      warnings.push(...trRes.warnings);
      for (let k = 0; k < testIdx.length; k++) {
        const r = rawRows[testIdx[k]];
        for (let c = 0; c < CONTINUOUS_PREPROCESS_FEATURES.length; c++) {
          if (!Number.isFinite(testMat[k][c])) {
            filledCellsTest++;
            if (exampleFilledCells.length < 5) {
              exampleFilledCells.push({
                rowId: r.i,
                split: "test",
                column: CONTINUOUS_PREPROCESS_FEATURES[c],
                imputed: trRes.transformed[k][c],
              });
            }
          }
        }
      }
    }
  }

  const imputeReport: ImputeReport = {
    mode: config.imputeMode,
    runtimeLabel,
    runtimeMs: performance.now() - t0,
    iterations,
    warnings,
    eligibleNumericColumns: eligibleWithMissing,
    missingSummaries,
    filledCellsTrain,
    filledCellsTest,
    exampleFilledCells,
    sklearnVersion,
    pyodideVersion: config.imputeMode === "iterative_sklearn" ? (pyodideVersion ?? PYODIDE_VERSION) : undefined,
  };

  return new FittedPreprocessor({
    version,
    toggles,
    config,
    report: { version, config, extremeReports, imputeReport },
    plan,
    caps,
    medians,
    sklearnHandleId,
    sklearnBackend,
  });
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Artificial MCAR masking demonstration on development rows ONLY.
 * Estimates reconstruction error (RMSE / MAE) on intentionally hidden known values
 * without claiming ground-truth accuracy on genuinely unobserved cells.
 */
export async function runArtificialMaskDemo(params: {
  rawRows: BankRow[];
  trainIdx: Int32Array;
  maskRate: number;
  seed: number;
  config: PreprocessConfig;
  sklearnBackend?: SklearnImputerBackend;
}): Promise<MaskDemoReport> {
  const { rawRows, trainIdx, maskRate, seed, config, sklearnBackend } = params;
  const t0 = performance.now();
  const cols: ContinuousPreprocessFeature[] = ["age", "balance", "day", "campaign", "previous"];
  const maxRows = Math.min(trainIdx.length, 2500);
  const rng = mulberry32(seed);

  // Build ground-truth and masked matrices from development rows ONLY
  const truth: number[][] = new Array(maxRows);
  const masked: number[][] = new Array(maxRows);
  const maskFlags: boolean[][] = new Array(maxRows);
  const rowIds: number[] = new Array(maxRows);

  for (let i = 0; i < maxRows; i++) {
    const r = rawRows[trainIdx[i]];
    rowIds[i] = r.i;
    truth[i] = cols.map((c) => r[c]);
    masked[i] = new Array(cols.length);
    maskFlags[i] = new Array(cols.length);
    for (let c = 0; c < cols.length; c++) {
      const hide = rng() < maskRate;
      maskFlags[i][c] = hide;
      masked[i][c] = hide ? NaN : truth[i][c];
    }
  }

  // Median baseline on masked dev matrix
  const medians = cols.map((_, c) => {
    const obs: number[] = [];
    for (let i = 0; i < maxRows; i++) if (Number.isFinite(masked[i][c])) obs.push(masked[i][c]);
    obs.sort((a, b) => a - b);
    return quantileSorted(obs, 0.5);
  });

  let learnedPreds: number[][] | null = null;
  let learnedIterations: number | null = null;
  let sklearnVersion: string | undefined;

  if (sklearnBackend) {
    const fitRes = await sklearnBackend.fitTransform(masked, cols, {
      maxIter: config.iterMaxIter,
      tol: config.iterTol,
      seed: config.iterSeed,
      initialStrategy: config.iterInitialStrategy,
    });
    learnedPreds = fitRes.transformedTrain;
    learnedIterations = fitRes.iterations;
    sklearnVersion = fitRes.sklearnVersion;
    sklearnBackend.dispose(fitRes.handleId);
  }

  const colReports: MaskDemoColumnError[] = [];
  const examples: MaskDemoReport["examples"] = [];

  for (let c = 0; c < cols.length; c++) {
    let count = 0;
    let medSq = 0;
    let medAbs = 0;
    let lrnSq = 0;
    let lrnAbs = 0;

    for (let i = 0; i < maxRows; i++) {
      if (!maskFlags[i][c]) continue;
      count++;
      const t = truth[i][c];
      const mp = medians[c];
      medSq += (mp - t) * (mp - t);
      medAbs += Math.abs(mp - t);
      const lp = learnedPreds ? learnedPreds[i][c] : null;
      if (lp !== null) {
        lrnSq += (lp - t) * (lp - t);
        lrnAbs += Math.abs(lp - t);
      }
      if (examples.length < 6 && (cols[c] === "balance" || cols[c] === "age" || cols[c] === "campaign")) {
        examples.push({ rowId: rowIds[i], column: cols[c], truth: t, medianPred: mp, learnedPred: lp });
      }
    }

    colReports.push({
      column: cols[c],
      maskedCount: count,
      medianRmse: count > 0 ? Math.sqrt(medSq / count) : 0,
      medianMae: count > 0 ? medAbs / count : 0,
      learnedRmse: count > 0 && learnedPreds ? Math.sqrt(lrnSq / count) : null,
      learnedMae: count > 0 && learnedPreds ? lrnAbs / count : null,
    });
  }

  return {
    maskRate,
    seed,
    nDevRows: maxRows,
    assumptionNote:
      "Artificial MCAR masking on development rows only (no label y, no duration, no holdout test rows). Estimates reconstruction error on intentionally hidden known values, not genuinely unobserved cells.",
    runtimeMs: performance.now() - t0,
    learnedIterations,
    sklearnVersion,
    columns: colReports,
    examples,
  };
}
