import type {
  AxisFeature,
  BankRow,
  BaselineResult,
  CustomerMath,
  CvReport,
  DecisionPolicy,
  FeatureToggles,
  Hyperparams,
  ImportanceItem,
  MaskDemoReport,
  PreprocessConfig,
  PreprocessReport,
  RegStats,
  RoundMetrics,
  StepMath,
  SurfaceGrid,
  SurrogateReport,
  TreeNodeJSON,
} from "../types";

export interface TestCustomer {
  rowIndex: number;
  label: string;
  y: 0 | 1;
}

export type WorkerIn =
  | {
      type: "init";
      runId: number;
      rows: BankRow[];
      toggles: FeatureToggles;
      hyper: Hyperparams;
      preprocess: PreprocessConfig;
    }
  | { type: "step"; runId: number }
  | {
      type: "surface";
      runId: number;
      xAxis: AxisFeature;
      yAxis: AxisFeature;
      size: number;
      round: number;
      requestId: number;
    }
  | {
      type: "inspect";
      runId: number;
      round: number;
      customerIndex: number | null;
      policy: DecisionPolicy;
      requestId: number;
    }
  | { type: "cv"; runId: number; folds: number; targetTrees?: number }
  | { type: "cvCancel" }
  | {
      type: "selectDevPolicy";
      runId: number;
      folds: number;
      cost: number;
      value: number;
      targetTrees: number;
      requestId: number;
    }
  | {
      type: "maskDemo";
      runId: number;
      maskRate: number;
      seed: number;
      requestId: number;
    };

export type WorkerOut =
  | {
      type: "ready";
      runId: number;
      preprocessorVersion: number;
      preprocessReport: PreprocessReport;
      baselines: BaselineResult[];
      nTrain: number;
      nTest: number;
      nFeatures: number;
      featureGroups: string[];
      baseScore: number;
      trainY: Uint8Array;
      testY: Uint8Array;
      trainProb: Float64Array;
      testProb: Float64Array;
      metrics: RoundMetrics;
      customers: TestCustomer[];
      testMeta: {
        age: number[];
        balance: number[];
        campaign: number[];
        pdays: number[];
        previous: number[];
        year: number[];
        duration: number[];
        day: number[];
      };
    }
  | {
      type: "round";
      runId: number;
      trees: number;
      tree: TreeNodeJSON;
      metrics: RoundMetrics;
      importance: ImportanceItem[];
      regStats: RegStats;
      trainProb: Float64Array;
      testProb: Float64Array;
    }
  | {
      type: "surface";
      requestId: number;
      grid: SurfaceGrid;
    }
  | {
      type: "inspect";
      runId: number;
      requestId: number;
      round: number;
      stepMath: StepMath | null;
      customerMath: CustomerMath | null;
      surrogate: SurrogateReport | null;
      /** Signed/abs residuals BEFORE tree #round (|y - p_{round-1}|). */
      residualsBefore: number[] | null;
      /** Residuals AFTER tree #round (|y - p_{round}|). */
      residualsAfter: number[] | null;
    }
  | {
      type: "cvProgress";
      runId: number;
      done: number;
      total: number;
    }
  | {
      type: "cvDone";
      runId: number;
      report: CvReport;
    }
  | {
      type: "cvCancelled";
    }
  | {
      type: "devPolicyDone";
      runId: number;
      requestId: number;
      policy: DecisionPolicy;
      oofProfit: number;
      oofRows: number;
      folds: number;
      targetTrees: number;
    }
  | {
      type: "maskDemoDone";
      runId: number;
      requestId: number;
      report: MaskDemoReport;
    }
  | {
      type: "pyodideStatus";
      status: string;
    }
  | {
      type: "error";
      message: string;
    };
