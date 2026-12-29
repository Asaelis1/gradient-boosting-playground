import { policyLabel } from "../ml/metrics";
import type { CustomerMath } from "../types";

function fmt(n: number, d = 3): string {
  const sign = n > 0 ? "+" : n < 0 ? "−" : "";
  return `${sign}${Math.abs(n).toFixed(d)}`;
}

export function Waterfall({ math }: { math: CustomerMath | null }) {
  if (!math) {
    return <div className="muted">Pick a test customer to see the additive log-odds breakdown.</div>;
  }

  const ranked = math.contributions
    .map((c) => c)
    .sort((a, b) => Math.abs(b.update) - Math.abs(a.update));
  const top = ranked.slice(0, 8);
  const topRounds = new Set(top.map((c) => c.round));
  const rest = math.contributions.filter((c) => !topRounds.has(c.round));
  const restSum = rest.reduce((s, c) => s + c.update, 0);
  const rows = [
    { label: "Base log-odds F₀", value: math.baseScore, kind: "base" as const },
    ...top
      .slice()
      .sort((a, b) => a.round - b.round)
      .map((c) => ({ label: `Tree ${c.round} · η · hₘ(x)`, value: c.update, kind: "tree" as const })),
    ...(rest.length
      ? [{ label: `Other ${rest.length} trees`, value: restSum, kind: "tree" as const }]
      : []),
    { label: "Final log-odds Fₘ(x)", value: math.rawScore, kind: "final" as const },
  ];
  const maxAbs = Math.max(0.2, ...rows.map((r) => Math.abs(r.value)));

  return (
    <div className="waterfall">
      <p className="fine">{math.summary}</p>
      {rows.map((row) => (
        <div className={`wf-row ${row.kind}`} key={row.label}>
          <span className="wf-label">{row.label}</span>
          <span className="wf-bar-wrap">
            <span
              className={`wf-bar ${row.value >= 0 ? "pos" : "neg"}`}
              style={{ width: `${(Math.abs(row.value) / maxAbs) * 100}%` }}
            />
          </span>
          <span className="wf-val">{row.kind === "tree" ? fmt(row.value) : row.value.toFixed(3)}</span>
        </div>
      ))}
      <div className="wf-result">
        <div>
          <span>P(subscribe)</span>
          <strong>{math.probability.toFixed(3)}</strong>
        </div>
        <div>
          <span>Policy</span>
          <strong>{policyLabel(math.policy)}</strong>
        </div>
        <div>
          <span>Decision</span>
          <strong className={math.call ? "call" : "skip"}>{math.call ? "Call" : "Skip"}</strong>
        </div>
      </div>
    </div>
  );
}
