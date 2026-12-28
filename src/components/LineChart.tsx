import { useEffect, useRef } from "react";

export interface Series {
  label: string;
  color: string;
  values: (number | null)[];
}

interface Props {
  series: Series[];
  yMin?: number;
  yMax?: number;
  xLabel: string;
  yLabel: string;
  height?: number;
  markerX?: number;
  vLines?: { x: number; color: string; label?: string }[];
  xValues?: number[];
}

export function LineChart({
  series,
  yMin,
  yMax,
  xLabel,
  yLabel,
  height = 150,
  markerX,
  vLines,
  xValues,
}: Props) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = canvas.clientWidth || 320;
    const cssH = height;
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, cssW, cssH);

    const pad = { l: 38, r: 10, t: 10, b: 24 };
    const w = cssW - pad.l - pad.r;
    const h = cssH - pad.t - pad.b;
    const n = Math.max(1, ...series.map((s) => s.values.length));
    const xs = xValues ?? Array.from({ length: n }, (_, i) => i);
    const x0 = xs[0] ?? 0;
    const x1 = xs[xs.length - 1] ?? 1;
    let lo = yMin ?? Infinity;
    let hi = yMax ?? -Infinity;
    if (yMin === undefined || yMax === undefined) {
      for (const s of series) {
        for (const v of s.values) {
          if (v === null) continue;
          if (yMin === undefined) lo = Math.min(lo, v);
          if (yMax === undefined) hi = Math.max(hi, v);
        }
      }
    }
    if (!Number.isFinite(lo)) lo = 0;
    if (!Number.isFinite(hi) || hi === lo) hi = lo + 1;
    const padY = (hi - lo) * 0.08;
    if (yMin === undefined) lo -= padY;
    if (yMax === undefined) hi += padY;

    const X = (x: number) => pad.l + ((x - x0) / (x1 - x0 || 1)) * w;
    const Y = (y: number) => pad.t + (1 - (y - lo) / (hi - lo || 1)) * h;

    ctx.strokeStyle = "#ece7dc";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 3; i++) {
      const y = pad.t + (h * i) / 3;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + w, y);
      ctx.stroke();
    }

    ctx.fillStyle = "#7a7468";
    ctx.font = "10px IBM Plex Sans, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(hi.toFixed(2), pad.l - 4, pad.t + 8);
    ctx.fillText(lo.toFixed(2), pad.l - 4, pad.t + h);
    ctx.textAlign = "center";
    ctx.fillText(xLabel, pad.l + w / 2, cssH - 6);
    ctx.save();
    ctx.translate(11, pad.t + h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();

    if (vLines) {
      for (const line of vLines) {
        ctx.strokeStyle = line.color;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(X(line.x), pad.t);
        ctx.lineTo(X(line.x), pad.t + h);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    for (const s of series) {
      if (s.values.length === 0) continue;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      let pen = false;
      s.values.forEach((v, i) => {
        if (v === null || !Number.isFinite(v)) {
          pen = false; // undefined points (e.g. single-class AUC) leave a gap
          return;
        }
        const x = X(xs[i] ?? i);
        const y = Y(v);
        if (!pen) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        pen = true;
      });
      ctx.stroke();
    }

    if (markerX !== undefined) {
      ctx.fillStyle = "#222";
      ctx.beginPath();
      ctx.arc(X(markerX), pad.t + 4, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }, [series, yMin, yMax, xLabel, yLabel, height, markerX, vLines, xValues]);

  return <canvas ref={ref} className="line-chart" style={{ width: "100%", height }} />;
}
