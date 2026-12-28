import type {
  AxisFeature,
  BankRow,
  CustomerMath,
  CvReport,
  FeatureToggles,
  Hyperparams,
  ImportanceItem,
  RegStats,
  RoundMetrics,
  StepMath,
  SurrogateReport,
  TreeNodeJSON,
} from "../types";

export interface TestCustomer {
  rowIndex: number;
  y: 0 | 1;
  age: number;
  job: string;
  month: string;
  balance: number;
}

export type WorkerIn =
  | {
      type: "init";
      rows: BankRow[];
      toggles: FeatureToggles;
      hyper: Hyperparams;
    }
  | { type: "step" }
  | {
      type: "heatmap";
      xAxis: AxisFeature;
      yAxis: AxisFeature;
      size: number;
    }
  | {
      type: "inspect";
      round: number;
      customerIndex: number | null;
      threshold: number;
      requestId: number;
    }
  | { type: "cv"; folds: number }
  | { type: "cvCancel" };

export type WorkerOut =
  | {
      type: "ready";
      nTrain: number;
      nTest: number;
      nFeatures: number;
      featureNames: string[];
      subscribeRate: number;
      metrics: RoundMetrics;
      history: RoundMetrics[];
      trainProb: number[];
      testProb: number[];
      yTrain: number[];
      yTest: number[];
      residuals: number[];
      testCustomers: TestCustomer[];
      surrogate: SurrogateReport;
    }
  | {
      type: "stepped";
      trees: number;
      tree: TreeNodeJSON;
      treesJSON: TreeNodeJSON[];
      metrics: RoundMetrics;
      history: RoundMetrics[];
      importance: ImportanceItem[];
      regStats: RegStats;
      testProb: number[];
      trainProb: number[];
      yTest: number[];
      yTrain: number[];
      residuals: number[];
      surrogate: SurrogateReport;
      zeroedLeaves: number;
    }
  | {
      type: "inspect";
      requestId: number;
      round: number;
      tree: TreeNodeJSON | null;
      residuals: number[];
      customer: CustomerMath | null;
      stepMath: StepMath;
    }
  | {
      type: "heatmap";
      size: number;
      values: number[];
      xMin: number;
      xMax: number;
      yMin: number;
      yMax: number;
    }
  | { type: "cvProgress"; done: number; total: number }
  | { type: "cvDone"; report: CvReport }
  | { type: "cvCancelled" }
  | { type: "error"; message: string };
