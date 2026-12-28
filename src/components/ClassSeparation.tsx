import { useCallback, useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { clipProb, logit, sigmoid, thresholdMetrics } from "../ml/metrics";

type AxisMode = "prob" | "logodds";

interface Props {
  yTest: number[];
  testProb: number[];
  threshold: number;
  trees: number;
  onChangeThreshold?: (p: number) => void;
  height?: number;
}

const P_MIN = 0.02;
const P_MAX = 0.85;
const GRID = 240;

function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/** Silverman's rule of thumb, with a floor so tiny samples still draw a smooth curve. */
function silverman(values: number[], floor: number): number {
  const n = values.length;
  if (n < 2) return floor;
  const mean = values.reduce((a, b) => a + b, 0) / n;
  let v = 0;
  for (const x of values) v += (x - mean) ** 2;
  const sd = Math.sqrt(v / (n - 1));
  const sorted = [...values].sort((a, b) => a - b);
  const iqr = quantile(sorted, 0.75) - quantile(sorted, 0.25);
  const spread = iqr > 0 ? Math.min(sd, iqr / 1.34) : sd;
  const h = 0.9 * spread * Math.pow(n, -0.2);
  return Math.max(floor, Number.isFinite(h) ? h : floor);
}

/**
 * Gaussian KDE evaluated on a grid. When `reflect` is set the domain is [0, 1] and the
 * data are mirrored across both boundaries so the density is not lost at the edges.
 */
function kde(values: number[], grid: number[], h: number, reflect: boolean): number[] {
  const out = new Array<number>(grid.length).fill(0);
  const n = values.length;
  if (n === 0) return out;
  const norm = 1 / (n * h * Math.sqrt(2 * Math.PI));
  const k = (d: number) => {
    const u = d / h;
    return u * u > 36 ? 0 : Math.exp(-0.5 * u * u);
  };
  for (let g = 0; g < grid.length; g++) {
    const x = grid[g];
    let s = 0;
    for (let i = 0; i < n; i++) {
      const xi = values[i];
      s += k(x - xi);
      if (reflect) s += k(x + xi) + k(x - (2 - xi));
    }
    out[g] = s * norm;
  }
  return out;
}

export function ClassSeparation({ yTest, testProb, threshold, trees, onChangeThreshold, height = 280 }: Props) {
  const [mode, setMode] = useState<AxisMode>("prob");
  const [width, setWidth] = useState(560);
  const wrapRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const dragging = useRef(false);
  const uid = useId().replace(/:/g, "");

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const update = () => setWidth(Math.max(280, el.clientWidth || 560));
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const model = useMemo(() => {
    const no: number[] = [];
    const yes: number[] = [];
    for (let i = 0; i < yTest.length; i++) {
      const p = testProb[i] ?? 0;
      if (yTest[i] === 1) yes.push(p);
      else no.push(p);
    }
    const tx = (p: number) => (mode === "prob" ? p : logit(clipProb(p)));
    let xMin: number;
    let xMax: number;
    if (mode === "prob") {
      xMin = 0;
      xMax = 1;
    } else {
      const all = [...no, ...yes].map(tx).sort((a, b) => a - b);
      const lo = all.length ? quantile(all, 0.005) : -4;
      const hi = all.length ? quantile(all, 0.995) : 4;
      const t = tx(threshold);
      // Always include the draggable threshold range [0.02, 0.85] so the line can reach both ends.
      xMin = Math.min(lo, t, logit(P_MIN)) - 0.4;
      xMax = Math.max(hi, t, logit(P_MAX)) + 0.4;
      if (xMax - xMin < 2) {
        const mid = (xMax + xMin) / 2;
        xMin = mid - 1;
        xMax = mid + 1;
      }
    }
    const grid = new Array<number>(GRID);
    for (let i = 0; i < GRID; i++) grid[i] = xMin + ((xMax - xMin) * i) / (GRID - 1);
    const noX = no.map(tx);
    const yesX = yes.map(tx);
    const floor = mode === "prob" ? 0.012 : 0.08;
    const hNo = silverman(noX, floor);
    const hYes = silverman(yesX, floor);
    const dNo = kde(noX, grid, hNo, mode === "prob");
    const dYes = kde(yesX, grid, hYes, mode === "prob");
    const peak = Math.max(1e-6, ...dNo, ...dYes);
    const counts = thresholdMetrics(yTest, testProb, threshold, 0, 0);
    return { grid, dNo, dYes, peak, xMin, xMax, counts, nNo: no.length, nYes: yes.length };
  }, [yTest, testProb, threshold, mode]);

  const pad = { l: 40, r: 14, t: 34, b: 34 };
  const W = width;
  const H = height;
  const w = W - pad.l - pad.r;
  const h = H - pad.t - pad.b;
  const { grid, dNo, dYes, peak, xMin, xMax, counts } = model;

  const X = (x: number) => pad.l + ((x - xMin) / (xMax - xMin)) * w;
  const Y = (d: number) => pad.t + (1 - d / peak) * h;
  const baseY = pad.t + h;
  const txThr = mode === "prob" ? threshold : logit(clipProb(threshold));
  const thrX = Math.max(pad.l, Math.min(pad.l + w, X(txThr)));

  const linePath = (d: number[]) =>
    d.map((v, i) => `${i === 0 ? "M" : "L"}${X(grid[i]).toFixed(2)},${Y(v).toFixed(2)}`).join(" ");
  const areaPath = (d: number[]) =>
    `${linePath(d)} L${X(grid[grid.length - 1]).toFixed(2)},${baseY} L${X(grid[0]).toFixed(2)},${baseY} Z`;

  // Region labels: each sits just above the density curve that bounds its region,
  // at the horizontal middle of that side of the threshold (kept inside the plot).
  const regionLabels = (() => {
    type Lbl = { key: "TN" | "FN" | "FP" | "TP"; x: number; y: number; w: number; count: number; stroke: string };
    const n = grid.length;
    const idxOf = (x: number) => {
      let best = 0;
      for (let i = 1; i < n; i++) if (Math.abs(grid[i] - x) < Math.abs(grid[best] - x)) best = i;
      return best;
    };
    const toData = (px: number) => xMin + ((px - pad.l) / w) * (xMax - xMin);
    const mk = (
      key: Lbl["key"],
      side: "left" | "right",
      curve: number[],
      count: number,
      stroke: string,
    ): Lbl => {
      const from = side === "left" ? pad.l : thrX;
      const to = side === "left" ? thrX : pad.l + w;
      const text = key + " " + count.toLocaleString();
      const lw = text.length * 6.4 + 12;
      let cx = (from + to) / 2;
      cx = Math.max(pad.l + lw / 2 + 2, Math.min(pad.l + w - lw / 2 - 2, cx));
      const d = curve[idxOf(toData(cx))];
      let y = Y(d) - 8;
      y = Math.max(pad.t + 16, Math.min(baseY - 6, y));
      return { key, x: cx, y, w: lw, count, stroke };
    };
    const tn = mk("TN", "left", dNo, counts.tn, "#9cc7e3");
    const fn = mk("FN", "left", dYes, counts.fn, "#f3c39a");
    const fp = mk("FP", "right", dNo, counts.fp, "#9cc7e3");
    const tp = mk("TP", "right", dYes, counts.tp, "#f2b8b0");
    const separate = (a: Lbl, b: Lbl) => {
      if (Math.abs(a.x - b.x) < (a.w + b.w) / 2 && Math.abs(a.y - b.y) < 18) {
        const upper = a.y <= b.y ? a : b;
        const lower = upper === a ? b : a;
        upper.y = Math.max(pad.t + 16, lower.y - 19);
        if (lower.y - upper.y < 18) lower.y = Math.min(baseY - 6, upper.y + 19);
      }
    };
    separate(tn, fn);
    separate(fp, tp);
    // If two labels on one side still collide horizontally (narrow side), stack them.
    const restack = (a: Lbl, b: Lbl) => {
      const overlapX = Math.abs(a.x - b.x) < (a.w + b.w) / 2 - 1;
      const overlapY = Math.abs(a.y - b.y) < 17;
      if (overlapX && overlapY) {
        const top = Math.min(a.y, b.y);
        a.y = Math.max(pad.t + 16, top - 19);
        b.y = a.y + 19;
      }
    };
    restack(fn, tn);
    restack(tp, fp);
    return [tn, fn, fp, tp];
  })();

  const setFromClientX = useCallback(
    (clientX: number) => {
      const svg = svgRef.current;
      if (!svg || !onChangeThreshold) return;
      const rect = svg.getBoundingClientRect();
      const scale = rect.width > 0 ? W / rect.width : 1;
      const px = (clientX - rect.left) * scale;
      const frac = Math.max(0, Math.min(1, (px - pad.l) / w));
      const x = xMin + frac * (xMax - xMin);
      let p = mode === "prob" ? x : sigmoid(x);
      p = Math.max(P_MIN, Math.min(P_MAX, p));
      onChangeThreshold(Math.round(p * 1000) / 1000);
    },
    [W, w, xMin, xMax, mode, onChangeThreshold, pad.l],
  );

  const onPointerDown = (e: PointerEvent<SVGSVGElement>) => {
    if (!onChangeThreshold) return;
    dragging.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    setFromClientX(e.clientX);
  };
  const onPointerMove = (e: PointerEvent<SVGSVGElement>) => {
    if (!dragging.current) return;
    setFromClientX(e.clientX);
  };
  const onPointerUp = (e: PointerEvent<SVGSVGElement>) => {
    dragging.current = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
  };
  const onKeyDown = (e: KeyboardEvent<SVGSVGElement>) => {
    if (!onChangeThreshold) return;
    const step = e.shiftKey ? 0.05 : 0.01;
    if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
      e.preventDefault();
      onChangeThreshold(Math.max(P_MIN, Math.round((threshold - step) * 1000) / 1000));
    } else if (e.key === "ArrowRight" || e.key === "ArrowUp") {
      e.preventDefault();
      onChangeThreshold(Math.min(P_MAX, Math.round((threshold + step) * 1000) / 1000));
    }
  };

  const ticks =
    mode === "prob"
      ? [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1].map((v) => ({ x: v, label: v.toFixed(1) }))
      : (() => {
          const span = xMax - xMin;
          const step = span > 12 ? 3 : span > 7 ? 2 : 1;
          const out: { x: number; label: string }[] = [];
          for (let v = Math.ceil(xMin / step) * step; v <= xMax; v += step) out.push({ x: v, label: String(v) });
          return out;
        })();

  const pillText = `Threshold p = ${threshold.toFixed(2)}`;
  const pillW = pillText.length * 6.2 + 14;
  const pillX = Math.max(pad.l, Math.min(pad.l + w - pillW, thrX - pillW / 2));


  return (
    <div className="kde-wrap" ref={wrapRef}>
      <div className="kde-head">
        <div className="tab-row compact kde-toggle" role="group" aria-label="X axis">
          <button className={mode === "prob" ? "tab on" : "tab"} onClick={() => setMode("prob")}>
            Probability p
          </button>
          <button className={mode === "logodds" ? "tab on" : "tab"} onClick={() => setMode("logodds")}>
            Log-odds F(x)
          </button>
        </div>
        <span className="fine kde-hint">
          Drag the dashed line to move the threshold · {trees} trees · test set
        </span>
      </div>
      <svg
        ref={svgRef}
        className="kde-svg"
        width={W}
        height={H}
        viewBox={`0 0 ${W} ${H}`}
        role="slider"
        tabIndex={0}
        aria-label="Classification threshold"
        aria-valuemin={P_MIN}
        aria-valuemax={P_MAX}
        aria-valuenow={threshold}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        onKeyDown={onKeyDown}
      >
        <defs>
          <clipPath id={`${uid}-left`}>
            <rect x={pad.l} y={0} width={Math.max(0, thrX - pad.l)} height={H} />
          </clipPath>
          <clipPath id={`${uid}-right`}>
            <rect x={thrX} y={0} width={Math.max(0, pad.l + w - thrX)} height={H} />
          </clipPath>
        </defs>

        {/* grid */}
        {ticks.map((t) => (
          <line key={`g${t.x}`} x1={X(t.x)} x2={X(t.x)} y1={pad.t} y2={baseY} stroke="#f1ece2" />
        ))}

        {/* four shaded regions */}
        <path d={areaPath(dNo)} fill="rgba(8,119,189,0.16)" clipPath={`url(#${uid}-left)`} />
        <path d={areaPath(dYes)} fill="rgba(244,117,33,0.22)" clipPath={`url(#${uid}-left)`} />
        <path d={areaPath(dNo)} fill="rgba(8,119,189,0.42)" clipPath={`url(#${uid}-right)`} />
        <path d={areaPath(dYes)} fill="rgba(226,74,58,0.30)" clipPath={`url(#${uid}-right)`} />

        {/* density curves */}
        <path d={linePath(dNo)} fill="none" stroke="#0877bd" strokeWidth={2} />
        <path d={linePath(dYes)} fill="none" stroke="#e24a3a" strokeWidth={2} />

        {/* axes */}
        <line x1={pad.l} x2={pad.l} y1={pad.t} y2={baseY} stroke="#d8d0c2" />
        <line x1={pad.l} x2={pad.l + w} y1={baseY} y2={baseY} stroke="#d8d0c2" />
        {ticks.map((t) => (
          <text key={`t${t.x}`} x={X(t.x)} y={baseY + 14} textAnchor="middle" className="kde-tick">
            {t.label}
          </text>
        ))}
        <text x={pad.l + w / 2} y={H - 4} textAnchor="middle" className="kde-axis">
          {mode === "prob" ? "Predicted probability p̂ = P(subscribe)" : "Log-odds F(x) = logit(p̂)"}
        </text>
        <text transform={`translate(12,${pad.t + h / 2}) rotate(-90)`} textAnchor="middle" className="kde-axis">
          Density (per class)
        </text>

        {/* region labels, anchored to the curve that bounds each region */}
        {regionLabels.map((lb) => (
          <g key={lb.key} className="kde-label">
            <rect
              x={lb.x - lb.w / 2}
              y={lb.y - 13}
              width={lb.w}
              height={17}
              rx={8.5}
              fill="rgba(255,255,255,0.86)"
              stroke={lb.stroke}
              strokeWidth={0.8}
            />
            <text x={lb.x} y={lb.y} textAnchor="middle" className={"kde-region " + lb.key.toLowerCase()}>
              {lb.key} {lb.count.toLocaleString()}
            </text>
          </g>
        ))}

        {/* threshold line + pill */}
        <line x1={thrX} x2={thrX} y1={pad.t - 4} y2={baseY} stroke="#2b2a27" strokeWidth={1.6} strokeDasharray="5 4" />
        <line
          className="kde-hit"
          x1={thrX}
          x2={thrX}
          y1={pad.t - 4}
          y2={baseY}
          stroke="transparent"
          strokeWidth={18}
        />
        <circle cx={thrX} cy={baseY} r={5} fill="#2b2a27" stroke="#fff" strokeWidth={1.5} className="kde-handle" />
        <g className="kde-pill">
          <rect x={pillX} y={4} width={pillW} height={20} rx={10} fill="#2b2a27" />
          <text x={pillX + pillW / 2} y={18} textAnchor="middle" className="kde-pill-text">
            {pillText}
          </text>
        </g>
      </svg>
      <div className="legend-inline">
        <span className="swatch blue" /> Not subscribed (y = 0) · {model.nNo.toLocaleString()}
        <span className="swatch coral" /> Subscribed (y = 1) · {model.nYes.toLocaleString()}
        <span className="kde-legend-note">
          Left of the line = Skip · right = Call. Each curve is its own class density, so the rare Yes class stays
          visible.
        </span>
      </div>
    </div>
  );
}
