import { thresholdMetrics, type ThresholdMetrics } from "../ml/metrics";

interface Props {
  yTest: number[];
  testProb: number[];
  threshold: number;
  callCost: number;
  depositValue: number;
  trees: number;
  onSelectThreshold: (p: number) => void;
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
  threshold,
  callCost,
  depositValue,
  trees,
  onSelectThreshold,
}: Props) {
  const n = yTest.length;
  const live = thresholdMetrics(yTest, testProb, threshold, callCost, depositValue);
  const breakEven = depositValue > 0 ? Math.min(0.99, Math.max(0.001, callCost / depositValue)) : 0.5;
  const breakEvenRounded = Number(breakEven.toFixed(3));

  const rows: { key: string; label: string; p: number; m: ThresholdMetrics }[] = [
    {
      key: "breakeven",
      label: `Break-even (p = ${breakEven.toFixed(3)})`,
      p: breakEvenRounded,
      m: thresholdMetrics(yTest, testProb, breakEvenRounded, callCost, depositValue),
    },
    {
      key: "current",
      label: `Current slider (p = ${threshold.toFixed(3)})`,
      p: threshold,
      m: live,
    },
    {
      key: "default",
      label: "Default (p = 0.50)",
      p: 0.5,
      m: thresholdMetrics(yTest, testProb, 0.5, callCost, depositValue),
    },
  ];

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
      <div className="cm-grid" role="table" aria-label={`Confusion matrix at threshold ${threshold.toFixed(3)}`}>
        <div className="cm-corner" />
        <div className="cm-colhead">
          Predicted: Call <small>p̂ ≥ {threshold.toFixed(3)}</small>
        </div>
        <div className="cm-colhead">
          Predicted: Skip <small>p̂ &lt; {threshold.toFixed(3)}</small>
        </div>

        <div className="cm-rowhead">
          Actual: Subscribed <small>y = 1</small>
        </div>
        {cell("tp", "TP", live.tp, `${euro(tpNet)} net per customer`, `total ${euro(tpNet * live.tp)}`)}
        {cell("fn", "FN", live.fn, "€0", "missed opportunity")}

        <div className="cm-rowhead">
          Actual: Not subscribed <small>y = 0</small>
        </div>
        {cell("fp", "FP", live.fp, `${euro(-callCost)} per customer`, `total ${euro(-callCost * live.fp)}`)}
        {cell("tn", "TN", live.tn, "€0", "saved (no call)")}
      </div>

      <div className="cm-summary">
        <span>
          Precision <strong>{live.precision.toFixed(3)}</strong>
        </span>
        <span>
          Recall <strong>{live.recall.toFixed(3)}</strong>
        </span>
        <span>
          FPR <strong>{live.fpr.toFixed(3)}</strong>
        </span>
        <span>
          Specificity <strong>{live.specificity.toFixed(3)}</strong>
        </span>
        <span>
          Accuracy <strong>{live.accuracy.toFixed(3)}</strong>
        </span>
        <span>
          Net profit <strong>{euro(live.profit)}</strong>
        </span>
      </div>

      <h4 className="cm-compare-title">
        Compare Thresholds (p) <small>· {trees} trees · click a row to move the slider</small>
      </h4>
      <div className="cm-table-scroll">
        <table className="cm-table">
          <thead>
            <tr>
              <th>Rule</th>
              <th>p</th>
              <th>TP</th>
              <th>FP</th>
              <th>FN</th>
              <th>TN</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>FPR</th>
              <th>Net Profit (€)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => {
              const active = Math.abs(row.p - threshold) < 0.0005;
              return (
                <tr
                  key={row.key}
                  className={`${row.key === "current" ? "cm-current" : ""} ${active ? "cm-active" : ""}`}
                  tabIndex={0}
                  role="button"
                  title={`Set threshold to ${row.p.toFixed(3)}`}
                  onClick={() => onSelectThreshold(row.p)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onSelectThreshold(row.p);
                    }
                  }}
                >
                  <td>{row.label}</td>
                  <td>{row.p.toFixed(3)}</td>
                  <td>{row.m.tp.toLocaleString()}</td>
                  <td>{row.m.fp.toLocaleString()}</td>
                  <td>{row.m.fn.toLocaleString()}</td>
                  <td>{row.m.tn.toLocaleString()}</td>
                  <td>{row.m.precision.toFixed(3)}</td>
                  <td>{row.m.recall.toFixed(3)}</td>
                  <td>{row.m.fpr.toFixed(3)}</td>
                  <td>{euro(row.m.profit)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
