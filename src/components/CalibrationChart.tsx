import type { CalibrationBin } from "../ml/metrics";

export function CalibrationChart({
  bins,
  brier,
  rows,
}: {
  bins: CalibrationBin[];
  brier: number | null;
  rows: number;
}) {
  const w = 360;
  const h = 240;
  const pad = { l: 42, r: 12, t: 12, b: 36 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;
  const x = (v: number) => pad.l + v * iw;
  const y = (v: number) => pad.t + (1 - v) * ih;
  return (
    <figure className="chart-figure">
      <svg viewBox={`0 0 ${w} ${h}`} className="chart-svg" role="img" aria-label="Calibration reliability diagram">
        <rect x={pad.l} y={pad.t} width={iw} height={ih} fill="#faf8f4" stroke="#e4ddd0" />
        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} stroke="#999999" strokeDasharray="4 3" />
        {bins
          .filter((b) => b.count > 0)
          .map((b) => (
            <circle key={b.lo} cx={x(b.meanPred)} cy={y(b.observed)} r={Math.max(3, Math.min(9, Math.sqrt(b.count)))} fill="#0072B2" />
          ))}
        <text x={w / 2} y={h - 8} textAnchor="middle" fontSize={11} fill="#6f6a60">
          Mean predicted probability
        </text>
        <text x={12} y={h / 2} textAnchor="middle" fontSize={11} fill="#6f6a60" transform={`rotate(-90 12 ${h / 2})`}>
          Observed frequency
        </text>
      </svg>
      <figcaption>
        Test set · {rows.toLocaleString()} rows · Brier {brier === null ? "N/A" : brier.toFixed(3)} · dashed line is perfect calibration
      </figcaption>
    </figure>
  );
}
