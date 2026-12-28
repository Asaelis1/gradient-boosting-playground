import type { ImportanceItem, RegStats } from "../types";

interface Props {
  items: ImportanceItem[];
  regStats: RegStats;
  trees: number;
}

export function ImportanceChart({ items, regStats, trees }: Props) {
  if (items.length === 0) {
    return <div className="muted">Feature importance appears after the first tree.</div>;
  }
  const max = Math.max(1e-9, ...items.map((i) => i.gain));
  const total = items.length;
  const pruned = items.filter((i) => i.splits === 0).length;
  const used = total - pruned;
  // Used groups first (by gain), pruned groups at the bottom.
  const ordered = [...items.filter((i) => i.splits > 0), ...items.filter((i) => i.splits === 0)];

  return (
    <div className="importance-wrap">
      <div className="imp-summary">
        <strong>
          {used} / {total} features used
        </strong>{" "}
        · {pruned} pruned
        <span className="imp-summary-sub"> · {trees} trees · {regStats.totalSplits} splits</span>
      </div>
      <div className="imp-scoreboard" title="Counts across all built trees">
        <span>
          Regularization impact: L1 (α) zeroed <strong>{regStats.l1ZeroedLeaves}</strong>{" "}
          {regStats.l1ZeroedLeaves === 1 ? "leaf" : "leaves"}
        </span>
        <span>
          · γ blocked <strong>{regStats.gammaBlockedSplits}</strong>{" "}
          {regStats.gammaBlockedSplits === 1 ? "split" : "splits"}
        </span>
        <span>
          · <strong>{pruned}</strong> {pruned === 1 ? "feature" : "features"} pruned
        </span>
      </div>
      <div className="importance">
        {ordered.map((item) => {
          const isPruned = item.splits === 0;
          const noise = item.group === "random_noise";
          return (
            <div className={"imp-row" + (isPruned ? " pruned" : "") + (noise ? " noise" : "")} key={item.group}>
              <span className="imp-name" title={item.group}>
                {item.group}
              </span>
              <span className="imp-bar-wrap">
                {!isPruned && (
                  <span
                    className={"imp-bar" + (item.group === "duration" ? " leak" : "") + (noise ? " noise" : "")}
                    style={{ width: (item.gain / max) * 100 + "%" }}
                  />
                )}
              </span>
              {isPruned ? (
                <span className="imp-pruned-badge">pruned (0 splits)</span>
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
