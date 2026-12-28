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
  threshold: number;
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

export interface Snapshot {
  trees: number;
  maxTrees: number;
  baseScore: number;
  tree: TreeNodeJSON | null;
  treesJSON: TreeNodeJSON[];
  metrics: RoundMetrics;
  history: RoundMetrics[];
  importance: ImportanceItem[];
  regStats: RegStats;
  testProb: Float64Array;
  trainProb: Float64Array;
  heatmap: Float32Array | null;
  heatmapSize: number;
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
  splitMode: "stratified",
};
