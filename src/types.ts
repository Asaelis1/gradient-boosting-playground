export type YesNo = "yes" | "no";

export interface BankRow {
  i: number;
  age: number;
  job: string;
  marital: string;
  education: string;
  default: string;
  balance: number;
  housing: string;
  loan: string;
  contact: string;
  day: number;
  month: string;
  duration: number;
  campaign: number;
  pdays: number;
  previous: number;
  poutcome: string;
  year: number;
  y: 0 | 1;
}

export interface DatasetFile {
  source: string;
  url: string;
  fullRows: number;
  fullSubscribeRate: number;
  fullYearCounts: Record<string, number>;
  fullYearRates: Record<string, number>;
  sampleRows: number;
  sampleSubscribeRate: number;
  note: string;
  rows: BankRow[];
}

export interface CompactDatasetFile {
  format: "columnar-v1";
  source: string;
  url: string;
  fullRows: number;
  fullSubscribeRate: number;
  fullYearCounts: Record<string, number>;
  fullYearRates: Record<string, number>;
  note: string;
  dicts: Record<string, string[]>;
  cols: Record<string, number[]>;
}

export interface FeatureToggles {
  numeric: boolean;
  categorical: boolean;
  missingCleanup: boolean;
  year: boolean;
  durationLeak: boolean;
  /** Demo feature: deterministic pseudo-random noise, independent of y. */
  randomNoise: boolean;
}

export type SplitMode = "stratified" | "chronological";

export type CvMode = "holdout" | "kfold";

/** Explicit decision policy — never clamped to [0.02, 0.85] and never rounded before applying. */
export type DecisionPolicy =
  | { kind: "call-none" }
  | { kind: "call-all" }
  | { kind: "threshold"; value: number };

export type PolicySource = "break-even" | "dev-oof" | "manual" | "hindsight-test";

export type ExtremeMode = "none" | "winsorize" | "signed_log";
export type ImputeMode = "native" | "median" | "iterative_sklearn";

export const CONTINUOUS_PREPROCESS_FEATURES = [
  "age",
  "balance",
  "day",
  "campaign",
  "previous",
] as const;

export type ContinuousPreprocessFeature = (typeof CONTINUOUS_PREPROCESS_FEATURES)[number];

export interface PreprocessConfig {
  extremeMode: ExtremeMode;
  winsorLowerPct: number;
  winsorUpperPct: number;
  extremeFeatures: ContinuousPreprocessFeature[];
  imputeMode: ImputeMode;
  addMissingIndicators: boolean;
  iterMaxIter: number;
  iterTol: number;
  iterSeed: number;
  iterInitialStrategy: "mean" | "median";
}

export const DEFAULT_PREPROCESS: PreprocessConfig = {
  extremeMode: "none",
  winsorLowerPct: 1,
  winsorUpperPct: 99,
  extremeFeatures: ["balance", "campaign", "previous"],
  imputeMode: "native",
  addMissingIndicators: true,
  iterMaxIter: 10,
  iterTol: 1e-3,
  iterSeed: 42,
  iterInitialStrategy: "median",
};

export interface NumericSummaryStats {
  min: number;
  p01: number;
  median: number;
  p99: number;
  max: number;
  mean: number;
  std: number;
}

export interface ExtremeFeatureReport {
  feature: ContinuousPreprocessFeature;
  mode: ExtremeMode;
  lowerBound: number | null;
  upperBound: number | null;
  cappedLowCount: number;
  cappedHighCount: number;
  changedCount: number;
  totalTrain: number;
  pctChanged: number;
  before: NumericSummaryStats;
  after: NumericSummaryStats;
  examples: { rowId: number; before: number; after: number }[];
}

export interface MissingColumnSummary {
  column: string;
  trainMissing: number;
  testMissing: number;
  eligible: boolean;
  note: string;
}

export interface ImputeReport {
  mode: ImputeMode;
  runtimeLabel: string;
  runtimeMs: number;
  iterations: number | null;
  warnings: string[];
  eligibleNumericColumns: string[];
  missingSummaries: MissingColumnSummary[];
  filledCellsTrain: number;
  filledCellsTest: number;
  exampleFilledCells: { rowId: number; split: "dev" | "test"; column: string; imputed: number }[];
  sklearnVersion?: string;
  pyodideVersion?: string;
}

export interface MaskDemoColumnError {
  column: string;
  maskedCount: number;
  medianRmse: number;
  medianMae: number;
  learnedRmse: number | null;
  learnedMae: number | null;
}

export interface MaskDemoReport {
  maskRate: number;
  seed: number;
  nDevRows: number;
  assumptionNote: string;
  runtimeMs: number;
  learnedIterations: number | null;
  sklearnVersion?: string;
  columns: MaskDemoColumnError[];
  examples: { rowId: number; column: string; truth: number; medianPred: number; learnedPred: number | null }[];
}

export interface PreprocessReport {
  version: number;
  config: PreprocessConfig;
  extremeReports: ExtremeFeatureReport[];
  imputeReport: ImputeReport;
}

export interface Hyperparams {
  learningRate: number;
  maxLeafNodes: number;
  /** Maximum tree depth (root = 0). 1 = stumps. */
  maxDepth: number;
  minSamplesLeaf: number;
  l1: number;
  l2: number;
  minSplitGain: number;
  subsample: number;
  trainRatio: number;
  splitMode: SplitMode;
}

export interface EncodedFeature {
  name: string;
  group: string;
  kind: "numeric" | "binary";
}

export interface EncodedTable {
  features: EncodedFeature[];
  /** Column-major values; NaN means missing. */
  columns: Float64Array[];
  y: Uint8Array;
  n: number;
}

export interface TreeNodeJSON {
  leaf: boolean;
  value: number;
  n: number;
  feature?: string;
  group?: string;
  threshold?: number;
  missingLeft?: boolean;
  /** Pure missing-vs-observed split: NaN rows go to the missing side, every finite value to the other. */
  missingOnly?: boolean;
  gain?: number;
  zeroed?: boolean;
  sumG?: number;
  sumH?: number;
  leftG?: number;
  leftH?: number;
  rightG?: number;
  rightH?: number;
  weight?: number;
  left?: TreeNodeJSON;
  right?: TreeNodeJSON;
}

export interface StepMath {
  round: number;
  eta: number;
  alpha: number;
  lambda: number;
  gamma: number;
  /** Whether the split & leaf examples come directly from the selected customer's path through this tree. */
  alignedWithCustomer: boolean;
  customerLabel: string;
  example: {
    rowIndex: number;
    y: 0 | 1;
    fPrev: number;
    fNow: number;
    pPrev: number;
    pNow: number;
    g: number;
    h: number;
  } | null;
  split: {
    feature: string;
    parentG: number;
    parentH: number;
    leftG: number;
    leftH: number;
    rightG: number;
    rightH: number;
    rawGain: number;
    gainAfterGamma: number;
  } | null;
  leaf: {
    g: number;
    h: number;
    weight: number;
    shrunk: number;
  } | null;
}

export interface RocPoint {
  fpr: number;
  tpr: number;
  threshold: number;
}

export interface SurrogateReport {
  tree: TreeNodeJSON;
  depth: number;
  decisionMatch: number;
  r2: number;
  nTest: number;
  testPred: number[];
}

export interface CustomerContribution {
  round: number;
  update: number;
}

export interface CustomerMath {
  rowIndex: number;
  y: 0 | 1;
  baseScore: number;
  contributions: CustomerContribution[];
  rawScore: number;
  probability: number;
  call: boolean;
  policy: DecisionPolicy;
  summary: string;
}

export interface CvRound {
  trees: number;
  trainAucMean: number | null;
  valAucMean: number | null;
  valAucStd: number | null;
  valLossMean: number;
  valLossStd: number;
}

export interface CvFoldResult {
  fold: number;
  nTrain: number;
  nVal: number;
  valAuc: number | null;
  valLoss: number;
  trainAuc: number | null;
}

export interface CvReport {
  folds: number;
  mode: SplitMode;
  rounds: CvRound[];
  foldResults: CvFoldResult[];
  /** Out-of-fold predicted probabilities on development rows at bestTrees. */
  bestTrees: number;
  oofY: number[];
  oofProb: number[];
  /** Baseline CV results evaluated on the exact same folds & fold-local preprocessing. */
  baselines?: BaselineCvSummary[];
}

export interface BaselineCvSummary {
  name: string;
  valAucMean: number | null;
  valAucStd: number | null;
  valLossMean: number;
}

export interface BaselineResult {
  name: string;
  kind: "logistic" | "single_tree";
  trainAuc: number | null;
  testAuc: number | null;
  trainLoss: number;
  testLoss: number;
  testProb: number[];
  note: string;
}

export interface RoundMetrics {
  trees: number;
  /** null when undefined (only one class present). */
  trainAuc: number | null;
  testAuc: number | null;
  trainLoss: number;
  testLoss: number;
}

export interface ImportanceItem {
  group: string;
  gain: number;
  /** Number of accepted splits on this feature group across all built trees. */
  splits: number;
}

/** What regularization did across all built trees. */
export interface RegStats {
  /** Leaves whose weight was driven to exactly 0 by L1 (|G_j| <= alpha). */
  l1ZeroedLeaves: number;
  gammaBlockedSplits: number;
  totalSplits: number;
  /** Leaves whose weight is 0 because G_j = 0, not because of L1. */
  naturallyZeroLeaves: number;
  totalLeaves: number;
  /** Leaves with |S_alpha(G_j)| > 1e-12 and H_j > 0, used for the L2 shrinkage stats. */
  l2EligibleLeaves: number;
  /** Fractional same-leaf reduction lambda / (H_j + lambda), equally weighted over eligible leaves. */
  l2ShrinkageMedian: number | null;
  l2ShrinkageMean: number | null;
  l2ShrinkageMin: number | null;
  l2ShrinkageMax: number | null;
  /** Eligible terminal nodes where lambda = 0 would have allowed a split that the current lambda does not. */
  l2LostSplits: number;
  eligibleTerminalNodes: number;
  rootOnlyTrees: number;
  zeroUpdateRounds: number;
  stoppedByDepth: number;
  stoppedByLeafBudget: number;
  stoppedByMinSamples: number;
  stoppedByGain: number;
}

export interface SurfaceGrid {
  runId: number;
  preprocessorVersion: number;
  round: number;
  xAxis: AxisFeature;
  yAxis: AxisFeature;
  size: number;
  backgroundSize: number;
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  /** Row-major Float32Array of length size * size; iy=0 is yMax (top), iy=size-1 is yMin (bottom), ix=0 is xMin, ix=size-1 is xMax. */
  values: Float32Array;
}

export const NUMERIC_FEATURES = ["age", "balance", "day", "campaign", "pdays", "previous"] as const;
export const CATEGORICAL_FEATURES = [
  "job",
  "marital",
  "education",
  "contact",
  "month",
  "poutcome",
  "housing",
  "loan",
  "default",
] as const;

export const AXIS_FEATURES = [
  "age",
  "balance",
  "day",
  "campaign",
  "pdays",
  "previous",
  "year",
  "duration",
  "education",
  "month",
] as const;

export type AxisFeature = (typeof AXIS_FEATURES)[number];

export const FEATURE_UNITS: Record<AxisFeature, string> = {
  age: "years",
  balance: "€",
  day: "day of month",
  campaign: "calls",
  pdays: "days",
  previous: "prior contacts",
  year: "year",
  duration: "seconds (leakage)",
  education: "level",
  month: "month",
};

export const MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"] as const;
export const EDUCATION_ORDER = ["primary", "secondary", "tertiary"] as const;

export const MAX_TREES = 100;

export const DEFAULT_TOGGLES: FeatureToggles = {
  numeric: true,
  categorical: true,
  missingCleanup: true,
  year: true,
  durationLeak: false,
  randomNoise: false,
};

export const DEFAULT_HYPER: Hyperparams = {
  learningRate: 0.05,
  maxLeafNodes: 15,
  maxDepth: 4,
  minSamplesLeaf: 25,
  l1: 0.5,
  l2: 5,
  minSplitGain: 0.05,
  subsample: 0.8,
  trainRatio: 0.7,
  splitMode: "chronological",
};
