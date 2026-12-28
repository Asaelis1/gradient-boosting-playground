import type { ImportanceItem } from "../types";

export function ImportanceChart({ items }: { items: ImportanceItem[] }) {
  const max = Math.max(1e-9, ...items.map((i) => i.gain));
  if (items.length === 0) {
    return <div className="muted">Feature importance appears after the first tree.</div>;
  }
  return (
    <div className="importance">
      {items.slice(0, 10).map((item) => (
        <div className="imp-row" key={item.group}>
          <span className="imp-name">{item.group}</span>
          <span className="imp-bar-wrap">
            <span
              className={`imp-bar ${item.group === "duration" ? "leak" : ""}`}
              style={{ width: `${(item.gain / max) * 100}%` }}
            />
          </span>
          <span className="imp-val">{item.gain.toFixed(1)}</span>
        </div>
      ))}
    </div>
  );
}
