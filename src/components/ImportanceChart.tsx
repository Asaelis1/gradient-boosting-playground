import type { ImportanceItem, RegStats } from "../types";

interface Props {
  items: ImportanceItem[];
  regStats: RegStats;
  trees: number;
}

function pct(v: number | null): string {
  return v === null ? "—" : (v * 100).toFixed(1) + "%";
}

export function ImportanceChart({ items, regStats, trees }: Props) {
  if (items.length === 0) {
    return <div className="muted">Feature importance appears after the first tree.</div>;
  }
  const max = Math.max(1e-9, ...items.map((i) => i.gain));
  const total = items.length;
  const unused = items.filter((i) => i.splits === 0).length;
  const used = total - unused;
  // Used groups first (by gain), unused groups at the bottom.
  const ordered = [...items.filter((i) => i.splits > 0), ...items.filter((i) => i.splits === 0)];
  const r = regStats;

  return (
    <div className="importance-wrap">
      <div className="imp-summary">
        <strong>
          {used} / {total} features used
        </strong>{" "}
        · {unused} unused
        <span className="imp-summary-sub"> · {trees} trees · {r.totalSplits} splits</span>
      </div>

      <div className="reg-block" title="Counts across all built trees">
        <div className="reg-title">Regularization &amp; L2 impact</div>
        <div className="reg-line">
          <span className="reg-key knob-lambda">L2 (λ) same-leaf shrinkage</span>{" "}
          {r.l2EligibleLeaves === 0 ? (
            <span>no eligible leaves</span>
          ) : (
            <span>
              median <strong>{pct(r.l2ShrinkageMedian)}</strong> · mean <strong>{pct(r.l2ShrinkageMean)}</strong> · range{" "}
              <strong>
                {pct(r.l2ShrinkageMin)}–{pct(r.l2ShrinkageMax)}
              </strong>
            </span>
          )}
          <span className="reg-sub">
            {" "}
            across {r.l2EligibleLeaves} / {r.totalLeaves} leaves (equally weighted; λ / (Hⱼ + λ))
          </span>
        </div>
        <div className="reg-line">
          <span className="reg-key knob-lambda">L2 lost split opportunities</span>{" "}
          <strong>{r.l2LostSplits}</strong> of <strong>{r.eligibleTerminalNodes}</strong> eligible terminal nodes
          <span className="reg-sub"> (would split if λ = 0)</span>
        </div>
        <div className="reg-line">
          <span className="reg-key knob-alpha">L1 (α) zeroed</span> <strong>{r.l1ZeroedLeaves}</strong> leaves
          <span className="reg-sub"> · naturally zero leaves {r.naturallyZeroLeaves}</span> ·{" "}
          <span className="reg-key knob-gamma">γ blocked</span> <strong>{r.gammaBlockedSplits}</strong> terminal nodes ·
          root-only trees <strong>{r.rootOnlyTrees}</strong> · zero-update rounds <strong>{r.zeroUpdateRounds}</strong> ·{" "}
          <strong>{unused}</strong> {unused === 1 ? "feature" : "features"} unused
        </div>
        <div className="reg-line">
          <span className="reg-key">Active stopping conditions</span> (final leaves): depth{" "}
          <strong>{r.stoppedByDepth}</strong> | leaf budget <strong>{r.stoppedByLeafBudget}</strong> | min samples{" "}
          <strong>{r.stoppedByMinSamples}</strong> | gain <strong>{r.stoppedByGain}</strong>
        </div>
      </div>

      <div className="importance">
        {ordered.map((item) => {
          const isUnused = item.splits === 0;
          const noise = item.group === "random_noise";
          return (
            <div className={"imp-row" + (isUnused ? " pruned" : "") + (noise ? " noise" : "")} key={item.group}>
              <span className="imp-name" title={item.group}>
                {item.group}
              </span>
              <span className="imp-bar-wrap">
                {!isUnused && (
                  <span
                    className={"imp-bar" + (item.group === "duration" ? " leak" : "") + (noise ? " noise" : "")}
                    style={{ width: (item.gain / max) * 100 + "%" }}
                  />
                )}
              </span>
              {isUnused ? (
                <span className="imp-pruned-badge">unused (0 splits)</span>
              ) : (
                <span className="imp-val">
                  <span className="imp-splits">
                    {item.splits} {item.splits === 1 ? "split" : "splits"}
                  </span>
                  {item.gain.toFixed(1)}
                </span>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
