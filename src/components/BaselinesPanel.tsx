import { evaluatePolicy, policyLabel } from "../ml/metrics";
import type { BaselineCvSummary, BaselineResult, DecisionPolicy, RoundMetrics } from "../types";

interface Props {
  gbdtMetrics: RoundMetrics;
  gbdtTestProb: number[];
  gbdtCvAuc?: { mean: number | null; std: number | null } | null;
  baselines: BaselineResult[];
  baselineCv?: BaselineCvSummary[];
  yTest: number[];
  policy: DecisionPolicy;
  callCost: number;
  depositValue: number;
}

function fmt(n: number | null | undefined, d = 3): string {
  if (n === null || n === undefined) return "N/A";
  return Number.isFinite(n) ? n.toFixed(d) : "—";
}

function euro(n: number): string {
  const sign = n < 0 ? "−" : n > 0 ? "+" : "";
  return `${sign}€${Math.abs(n).toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
}

export function BaselinesPanel({
  gbdtMetrics,
  gbdtTestProb,
  gbdtCvAuc,
  baselines,
  baselineCv,
  yTest,
  policy,
  callCost,
  depositValue,
}: Props) {
  const gbdtEv = evaluatePolicy(yTest, gbdtTestProb, policy, callCost, depositValue);

  const findCv = (name: string) => baselineCv?.find((b) => b.name === name);

  return (
    <div className="baselines-card">
      <div className="baselines-head">
        <h3>Model Comparison (Same Dev/Test Split &amp; Preprocessing)</h3>
        <span className="baselines-policy">Profit evaluated at active policy: {policyLabel(policy)}</span>
      </div>
      <div className="cm-table-wrap">
        <table className="cm-table">
          <thead>
            <tr>
              <th>Model</th>
              <th>Dev AUC</th>
              <th>CV Val AUC (dev folds)</th>
              <th>Test AUC</th>
              <th>Test Log-Loss</th>
              <th>Test Profit</th>
            </tr>
          </thead>
          <tbody>
            <tr className="active">
              <td><strong>GBDT ({gbdtMetrics.trees} trees)</strong></td>
              <td>{fmt(gbdtMetrics.trainAuc)}</td>
              <td>
                {gbdtCvAuc && gbdtCvAuc.mean !== null
                  ? `${fmt(gbdtCvAuc.mean)} ± ${fmt(gbdtCvAuc.std)}`
                  : "Run CV"}
              </td>
              <td><strong>{fmt(gbdtMetrics.testAuc)}</strong></td>
              <td>{fmt(gbdtMetrics.testLoss)}</td>
              <td className={gbdtEv.profit >= 0 ? "cm-pos" : "cm-neg"}>
                <strong>{euro(gbdtEv.profit)}</strong>
              </td>
            </tr>
            {baselines.map((b) => {
              const ev = evaluatePolicy(yTest, b.testProb, policy, callCost, depositValue);
              const cv = findCv(b.name);
              return (
                <tr key={b.name} title={b.note}>
                  <td>{b.name}</td>
                  <td>{fmt(b.trainAuc)}</td>
                  <td>
                    {cv && cv.valAucMean !== null
                      ? `${fmt(cv.valAucMean)} ± ${fmt(cv.valAucStd)}`
                      : "Run CV"}
                  </td>
                  <td>{fmt(b.testAuc)}</td>
                  <td>{fmt(b.testLoss)}</td>
                  <td className={ev.profit >= 0 ? "cm-pos" : "cm-neg"}>{euro(ev.profit)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
