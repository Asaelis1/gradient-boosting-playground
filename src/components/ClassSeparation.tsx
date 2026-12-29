import { useCallback, useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { clipProb, evaluatePolicy, logit, policyLabel, sigmoid } from "../ml/metrics";
import type { DecisionPolicy } from "../types";

type AxisMode = "prob" | "logodds";

interface Props {
  yTest: number[];
  testProb: number[];
  policy: DecisionPolicy;
  trees: number;
  onChangePolicy?: (p: DecisionPolicy) => void;
  height?: number;
}

const GRID = 240;

function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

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

export function ClassSeparation({ yTest, testProb, policy, trees, onChangePolicy, height = 280 }: Props) {
  const [mode, setMode] = useState<AxisMode>("prob");
  const [width, setWidth] = useState(560);
  const wrapRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const dragging = useRef(false);
  const uid = useId().replace(/:/g, "");

  const numericThr = policy.kind === "threshold" ? policy.value : policy.kind === "call-all" ? 0 : 1;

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
      const t = tx(numericThr);
      xMin = Math.min(lo, t, -4) - 0.4;
      xMax = Math.max(hi, t, 4) + 0.4;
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
    const counts = evaluatePolicy(yTest, testProb, policy, 0, 0);
    return { grid, dNo, dYes, peak, xMin, xMax, counts, nNo: no.length, nYes: yes.length };
  }, [yTest, testProb, policy, numericThr, mode]);

  const pad = { l: 40, r: 14, t: 34, b: 34 };
  const W = width;
  const H = height;
  const w = W - pad.l - pad.r;
  const h = H - pad.t - pad.b;
  const { grid, dNo, dYes, peak, xMin, xMax, counts } = model;

  const X = (x: number) => pad.l + ((x - xMin) / (xMax - xMin)) * w;
  const Y = (d: number) => pad.t + (1 - d / peak) * h;
  const baseY = pad.t + h;
  const txThr = mode === "prob" ? numericThr : logit(clipProb(numericThr));
  const thrX = Math.max(pad.l, Math.min(pad.l + w, X(txThr)));

  const linePath = (d: number[]) =>
    d.map((v, i) => `${i === 0 ? "M" : "L"}${X(grid[i]).toFixed(2)},${Y(v).toFixed(2)}`).join(" ");
  const areaPath = (d: number[]) =>
    `${linePath(d)} L${X(grid[grid.length - 1]).toFixed(2)},${baseY} L${X(grid[0]).toFixed(2)},${baseY} Z`;

  const setFromClientX = useCallback(
    (clientX: number) => {
      const svg = svgRef.current;
      if (!svg || !onChangePolicy) return;
      const rect = svg.getBoundingClientRect();
      const scale = rect.width > 0 ? W / rect.width : 1;
      const px = (clientX - rect.left) * scale;
      const frac = Math.max(0, Math.min(1, (px - pad.l) / w));
      const x = xMin + frac * (xMax - xMin);
      const p = Math.max(0, Math.min(1, mode === "prob" ? x : sigmoid(x)));
      onChangePolicy({ kind: "threshold", value: p });
    },
    [W, pad.l, w, xMin, xMax, mode, onChangePolicy],
  );

  const onPointerDown = (e: PointerEvent<SVGElement>) => {
    if (!onChangePolicy) return;
    dragging.current = true;
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    setFromClientX(e.clientX);
  };
  const onPointerMove = (e: PointerEvent<SVGElement>) => {
    if (!dragging.current) return;
    setFromClientX(e.clientX);
  };
  const onPointerUp = (e: PointerEvent<SVGElement>) => {
    if (!dragging.current) return;
    dragging.current = false;
    (e.currentTarget as Element).releasePointerCapture(e.pointerId);
  };
  const onKeyDown = (e: KeyboardEvent<SVGElement>) => {
    if (!onChangePolicy) return;
    const step = e.shiftKey ? 0.05 : 0.01;
    if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
      e.preventDefault();
      onChangePolicy({ kind: "threshold", value: Math.max(0, numericThr - step) });
    } else if (e.key === "ArrowRight" || e.key === "ArrowUp") {
      e.preventDefault();
      onChangePolicy({ kind: "threshold", value: Math.min(1, numericThr + step) });
    }
  };

  const ticks = mode === "prob" ? [0, 0.2, 0.4, 0.6, 0.8, 1] : [-4, -2, 0, 2, 4].filter((v) => v >= xMin && v <= xMax);

  return (
    <div className="sep-wrap" ref={wrapRef}>
      <div className="sep-head">
        <span className="sep-title">
          Score density at {trees} trees · Active: <strong>{policyLabel(policy)}</strong> (TN {counts.tn}, FN {counts.fn}, FP {counts.fp}, TP {counts.tp})
        </span>
        <div className="seg small">
          <button type="button" className={mode === "prob" ? "active" : ""} onClick={() => setMode("prob")}>
            P(subscribe)
          </button>
          <button type="button" className={mode === "logodds" ? "active" : ""} onClick={() => setMode("logodds")}>
            Log-odds
          </button>
        </div>
      </div>

      <svg
        ref={svgRef}
        className="sep-svg"
        viewBox={`0 0 ${W} ${H}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        role="slider"
        tabIndex={0}
        aria-label="Decision policy threshold"
        aria-valuemin={0}
        aria-valuemax={1}
        aria-valuenow={Number(numericThr.toFixed(4))}
        onKeyDown={onKeyDown}
      >
        <defs>
          <clipPath id={`left-${uid}`}>
            <rect x={pad.l} y={pad.t} width={Math.max(0, thrX - pad.l)} height={h} />
          </clipPath>
          <clipPath id={`right-${uid}`}>
            <rect x={thrX} y={pad.t} width={Math.max(0, pad.l + w - thrX)} height={h} />
          </clipPath>
        </defs>

        <rect x={pad.l} y={pad.t} width={w} height={h} fill="#faf8f4" stroke="#e4dfd5" />

        <path d={areaPath(dNo)} fill="rgba(8,119,189,0.16)" clipPath={`url(#left-${uid})`} />
        <path d={areaPath(dNo)} fill="rgba(244,117,33,0.22)" clipPath={`url(#right-${uid})`} />
        <path d={areaPath(dYes)} fill="rgba(244,117,33,0.14)" clipPath={`url(#left-${uid})`} />
        <path d={areaPath(dYes)} fill="rgba(22,128,60,0.24)" clipPath={`url(#right-${uid})`} />

        <path d={linePath(dNo)} fill="none" stroke="#E69F00" strokeWidth={2} />
        <path d={linePath(dYes)} fill="none" stroke="#56B4E9" strokeWidth={2} strokeDasharray="6 3" />

        {policy.kind === "threshold" && (
          <g>
            <line x1={thrX} y1={pad.t} x2={thrX} y2={baseY} stroke="#1c1b19" strokeWidth={2} strokeDasharray="4 3" />
            <rect x={Math.max(pad.l, Math.min(pad.l + w - 76, thrX - 38))} y={8} width={76} height={20} rx={4} fill="#1c1b19" />
            <text
              x={Math.max(pad.l + 38, Math.min(pad.l + w - 38, thrX))}
              y={22}
              textAnchor="middle"
              fill="#fff"
              fontSize={11}
              fontWeight={600}
            >
              {policyLabel(policy)}
            </text>
          </g>
        )}

        {policy.kind !== "threshold" && (
          <text x={pad.l + w / 2} y={22} textAnchor="middle" fill="#1c1b19" fontSize={12} fontWeight={700}>
            {policy.kind === "call-all" ? "Policy: Call all (100% called)" : "Policy: Call none (0% called)"}
          </text>
        )}

        {ticks.map((tk) => (
          <g key={tk} transform={`translate(${X(tk)}, ${baseY})`}>
            <line y2={5} stroke="#9c9488" />
            <text y={18} textAnchor="middle" fill="#5e5a52" fontSize={11}>
              {mode === "prob" ? tk.toFixed(1) : tk}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}
