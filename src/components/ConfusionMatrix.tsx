import { evaluatePolicy, policyEquals, policyLabel, type PolicyEvaluation } from "../ml/metrics";
import type { DecisionPolicy, PolicySource } from "../types";

interface Props {
  yTest: number[];
  testProb: number[];
  policy: DecisionPolicy;
  policySource: PolicySource;
  devOofPolicy: DecisionPolicy | null;
  hindsightPolicy: DecisionPolicy | null;
  callCost: number;
  depositValue: number;
  trees: number;
  onSelectPolicy: (p: DecisionPolicy, source: PolicySource) => void;
}

function euro(n: number, digits = 0): string {
  const sign = n < 0 ? "−" : n > 0 ? "+" : "";
  return `${sign}€${Math.abs(n).toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits })}`;
}

function pct(part: number, total: number): string {
  return total === 0 ? "0.0%" : `${((100 * part) / total).toFixed(1)}%`;
}

export function ConfusionMatrix({
  yTest,
  testProb,
  policy,
  policySource,
  devOofPolicy,
  hindsightPolicy,
  callCost,
  depositValue,
  trees,
  onSelectPolicy,
}: Props) {
  const n = yTest.length;
  const live = evaluatePolicy(yTest, testProb, policy, callCost, depositValue);

  const breakEvenRaw = depositValue > 0 ? callCost / depositValue : 1;
  const breakEvenPolicy: DecisionPolicy =
    breakEvenRaw > 1
      ? { kind: "call-none" }
      : breakEvenRaw <= 0
        ? { kind: "call-all" }
        : { kind: "threshold", value: breakEvenRaw };

  const rows: { key: string; label: string; p: DecisionPolicy; source: PolicySource; m: PolicyEvaluation }[] = [
    {
      key: "breakeven",
      label: `Break-even C/V (${policyLabel(breakEvenPolicy)})`,
      p: breakEvenPolicy,
      source: "break-even",
      m: evaluatePolicy(yTest, testProb, breakEvenPolicy, callCost, depositValue),
    },
  ];

  if (devOofPolicy) {
    rows.push({
      key: "devoof",
      label: `Dev OOF frozen (${policyLabel(devOofPolicy)})`,
      p: devOofPolicy,
      source: "dev-oof",
      m: evaluatePolicy(yTest, testProb, devOofPolicy, callCost, depositValue),
    });
  }

  rows.push({
    key: "current",
    label: `Active policy [${policySource}] (${policyLabel(policy)})`,
    p: policy,
    source: policySource,
    m: live,
  });

  rows.push({
    key: "default",
    label: "Default (p ≥ 0.500)",
    p: { kind: "threshold", value: 0.5 },
    source: "manual",
    m: evaluatePolicy(yTest, testProb, { kind: "threshold", value: 0.5 }, callCost, depositValue),
  });

  if (hindsightPolicy) {
    rows.push({
      key: "hindsight",
      label: `Hindsight best (test labels — ${policyLabel(hindsightPolicy)})`,
      p: hindsightPolicy,
      source: "hindsight-test",
      m: evaluatePolicy(yTest, testProb, hindsightPolicy, callCost, depositValue),
    });
  }

  const tpNet = depositValue - callCost;

  const cell = (
    kind: "tp" | "fn" | "fp" | "tn",
    label: string,
    count: number,
    impact: string,
    note: string,
  ) => (
    <div className={`cm-cell cm-${kind}`}>
      <span className="cm-tag">{label}</span>
      <strong className="cm-count">{count.toLocaleString()}</strong>
      <span className="cm-pct">{pct(count, n)} of test</span>
      <span className="cm-euro">{impact}</span>
      <span className="cm-note">{note}</span>
    </div>
  );

  return (
    <div className="cm-wrap">
      <div className="cm-grid" role="table" aria-label={`Confusion matrix for policy ${policyLabel(policy)}`}>
        <div className="cm-corner" />
        <div className="cm-colhead">
          Predicted: Call <small>{policyLabel(policy)}</small>
        </div>
        <div className="cm-colhead">
          Predicted: Skip <small>{policy.kind === "threshold" ? `p̂ < ${policy.value.toFixed(3)}` : policy.kind === "call-all" ? "none" : "all"}</small>
        </div>

        <div className="cm-rowhead">
          Actual: Subscribed <small>y = 1 ({(live.tp + live.fn).toLocaleString()})</small>
        </div>
        {cell("tp", "TP", live.tp, euro(live.tp * tpNet), `+€${tpNet} net each`)}
        {cell("fn", "FN", live.fn, "€0", "missed subscriber")}

        <div className="cm-rowhead">
          Actual: No <small>y = 0 ({(live.fp + live.tn).toLocaleString()})</small>
        </div>
        {cell("fp", "FP", live.fp, euro(-live.fp * callCost), `−€${callCost} wasted call`)}
        {cell("tn", "TN", live.tn, "€0", "saved call")}
      </div>

      <div className="cm-summary">
        <span>
          <strong>{live.called.toLocaleString()}</strong> called ({pct(live.called, n)})
        </span>
        <span>
          Precision <strong>{(live.precision * 100).toFixed(1)}%</strong>
        </span>
        <span>
          Recall <strong>{(live.recall * 100).toFixed(1)}%</strong>
        </span>
        <span className={live.profit >= 0 ? "cm-pos" : "cm-neg"}>
          Net profit <strong>{euro(live.profit)}</strong>
        </span>
        <span className="cm-trees">at {trees} trees</span>
      </div>

      <div className="cm-table-wrap">
        <table className="cm-table">
          <thead>
            <tr>
              <th>Policy</th>
              <th>Called</th>
              <th>TP</th>
              <th>FP</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>Profit</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const active = policyEquals(r.p, policy) && r.key === "current";
              return (
                <tr
                  key={r.key}
                  className={active ? "active" : ""}
                  onClick={() => onSelectPolicy(r.p, r.source)}
                  title="Click to apply this exact policy"
                >
                  <td>{r.label}</td>
                  <td>{r.m.called.toLocaleString()}</td>
                  <td>{r.m.tp.toLocaleString()}</td>
                  <td>{r.m.fp.toLocaleString()}</td>
                  <td>{(r.m.precision * 100).toFixed(1)}%</td>
                  <td>{(r.m.recall * 100).toFixed(1)}%</td>
                  <td className={r.m.profit >= 0 ? "cm-pos" : "cm-neg"}>{euro(r.m.profit)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
