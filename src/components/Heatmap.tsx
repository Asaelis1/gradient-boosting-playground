import { useEffect, useRef } from "react";
import { axisValue, formatAxisTick } from "../ml/features";
import type { AxisFeature, BankRow } from "../types";

const ORANGE = [244, 117, 33];
const BLUE = [8, 119, 189];

function mix(t: number): [number, number, number] {
  const u = Math.max(0, Math.min(1, t));
  if (u < 0.5) {
    const k = u / 0.5;
    return [
      Math.round(ORANGE[0] + (255 - ORANGE[0]) * k),
      Math.round(ORANGE[1] + (255 - ORANGE[1]) * k),
      Math.round(ORANGE[2] + (255 - ORANGE[2]) * k),
    ];
  }
  const k = (u - 0.5) / 0.5;
  return [
    Math.round(255 + (BLUE[0] - 255) * k),
    Math.round(255 + (BLUE[1] - 255) * k),
    Math.round(255 + (BLUE[2] - 255) * k),
  ];
}

/** Map P(subscribe) onto orange→white→blue with the midpoint near the 12% base rate. */
function probTone(p: number): number {
  const mid = 0.12;
  const hi = 0.32;
  if (p <= mid) return 0.5 * Math.max(0, p) / mid;
  return 0.5 + 0.5 * Math.min(1, (p - mid) / (hi - mid));
}

function surfaceTone(values: number[]): (p: number) => number {
  const sorted = values.slice().sort((a, b) => a - b);
  const at = (q: number) => {
    const i = (sorted.length - 1) * q;
    const lo = Math.floor(i);
    const hi = Math.min(sorted.length - 1, lo + 1);
    const w = i - lo;
    return sorted[lo] * (1 - w) + sorted[hi] * w;
  };
  const lo = at(0.08);
  const hi = at(0.92);
  if (hi - lo < 0.035) return probTone;
  return (p: number) => (p - lo) / (hi - lo);
}

interface Props {
  rows: BankRow[];
  trainIdx: Int32Array;
  testIdx: Int32Array;
  xAxis: AxisFeature;
  yAxis: AxisFeature;
  values: number[] | null;
  size: number;
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  residuals?: number[] | null;
  sizeByResidual?: boolean;
}

export function Heatmap({
  rows,
  trainIdx,
  testIdx,
  xAxis,
  yAxis,
  values,
  size,
  xMin,
  xMax,
  yMin,
  yMax,
  residuals = null,
  sizeByResidual = false,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const css = 420;
    canvas.width = css * dpr;
    canvas.height = css * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#f4f1ea";
    ctx.fillRect(0, 0, css, css);

    if (values && size > 1) {
      const tone = surfaceTone(values);
      const img = ctx.createImageData(size, size);
      for (let i = 0; i < values.length; i++) {
        const [r, g, b] = mix(tone(values[i]));
        const o = i * 4;
        img.data[o] = r;
        img.data[o + 1] = g;
        img.data[o + 2] = b;
        img.data[o + 3] = 255;
      }
      const off = document.createElement("canvas");
      off.width = size;
      off.height = size;
      const octx = off.getContext("2d");
      if (octx) {
        octx.putImageData(img, 0, 0);
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(off, 0, 0, css, css);
      }
    }

    const xSpan = xMax - xMin || 1;
    const ySpan = yMax - yMin || 1;
    let maxRes = 1e-6;
    if (sizeByResidual && residuals) {
      for (const r of residuals) maxRes = Math.max(maxRes, r);
    }
    const drawPts = (idx: Int32Array, test: boolean) => {
      const step = Math.max(1, Math.floor(idx.length / 700));
      for (let k = 0; k < idx.length; k += step) {
        const rowIndex = idx[k];
        const row = rows[rowIndex];
        const xv = Math.min(xMax, Math.max(xMin, axisValue(row, xAxis)));
        const yv = Math.min(yMax, Math.max(yMin, axisValue(row, yAxis)));
        const x = ((xv - xMin) / xSpan) * css;
        const y = (1 - (yv - yMin) / ySpan) * css;
        const residual = residuals?.[rowIndex] ?? 0;
        const radius = sizeByResidual ? 1.4 + 6.2 * (residual / maxRes) : test ? 2.4 : 2.8;
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, Math.PI * 2);
        ctx.fillStyle = row.y === 1 ? "rgba(8,119,189,0.9)" : "rgba(244,117,33,0.9)";
        ctx.fill();
        ctx.lineWidth = test ? 1.2 : 0.8;
        ctx.strokeStyle = test ? "rgba(255,255,255,0.95)" : "rgba(40,40,40,0.35)";
        ctx.stroke();
      }
    };
    drawPts(trainIdx, false);
    drawPts(testIdx, true);
  }, [rows, trainIdx, testIdx, xAxis, yAxis, values, size, xMin, xMax, yMin, yMax, residuals, sizeByResidual]);

  return (
    <div className="heatmap-wrap">
      <div className="heatmap-y">
        <span>{formatAxisTick(yAxis, yMax)}</span>
        <span className="axis-name">{yAxis}</span>
        <span>{formatAxisTick(yAxis, yMin)}</span>
      </div>
      <div>
        <canvas ref={canvasRef} className="heatmap-canvas" width={420} height={420} />
        <div className="heatmap-x">
          <span>{formatAxisTick(xAxis, xMin)}</span>
          <span className="axis-name">{xAxis}</span>
          <span>{formatAxisTick(xAxis, xMax)}</span>
        </div>
        <div className="colorbar">
          <span>lower on this surface</span>
          <span className="colorbar-ramp" />
          <span>higher on this surface</span>
        </div>
      </div>
    </div>
  );
}
