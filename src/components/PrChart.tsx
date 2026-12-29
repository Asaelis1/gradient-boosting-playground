import type { PrPoint } from "../ml/metrics";

export function PrChart({
  points,
  ap,
  baseline,
  rows,
}: {
  points: PrPoint[];
  ap: number | null;
  baseline: number;
  rows: number;
}) {
  const w = 360;
  const h = 240;
  const pad = { l: 42, r: 12, t: 12, b: 36 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;
  const x = (r: number) => pad.l + r * iw;
  const y = (p: number) => pad.t + (1 - p) * ih;
  const d = points.map((pt, i) => `${i === 0 ? "M" : "L"}${x(pt.recall).toFixed(1)},${y(pt.precision).toFixed(1)}`).join(" ");
  return (
    <figure className="chart-figure">
      <svg viewBox={`0 0 ${w} ${h}`} className="chart-svg" role="img" aria-label="Precision-recall curve">
        <rect x={pad.l} y={pad.t} width={iw} height={ih} fill="#faf8f4" stroke="#e4ddd0" />
        <line x1={pad.l} y1={y(baseline)} x2={pad.l + iw} y2={y(baseline)} stroke="#999999" strokeDasharray="2 4" />
        {d && <path d={d} fill="none" stroke="#0072B2" strokeWidth={2} />}
        <text x={w / 2} y={h - 8} textAnchor="middle" fontSize={11} fill="#6f6a60">
          Recall
        </text>
        <text x={12} y={h / 2} textAnchor="middle" fontSize={11} fill="#6f6a60" transform={`rotate(-90 12 ${h / 2})`}>
          Precision
        </text>
      </svg>
      <figcaption>
        Test set · {rows.toLocaleString()} rows · AP {ap === null ? "N/A" : ap.toFixed(3)} · dotted baseline = subscriber rate{" "}
        {baseline.toFixed(3)}
      </figcaption>
    </figure>
  );
}
