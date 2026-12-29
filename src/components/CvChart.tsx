import { useEffect, useRef } from "react";
import type { CvRound } from "../types";

interface Props {
  rounds: CvRound[];
  metric: "auc" | "loss";
  height?: number;
}

export function CvChart({ rounds, metric, height = 160 }: Props) {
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
    if (rounds.length === 0) return;

    const pad = { l: 38, r: 10, t: 10, b: 24 };
    const w = cssW - pad.l - pad.r;
    const h = cssH - pad.t - pad.b;
    const xs = rounds.map((r) => r.trees);
    const x0 = xs[0] ?? 0;
    const x1 = xs[xs.length - 1] ?? 1;
    const means: (number | null)[] = rounds.map((r) => (metric === "auc" ? r.valAucMean : r.valLossMean));
    const stds: number[] = rounds.map((r) => (metric === "auc" ? (r.valAucStd ?? 0) : r.valLossStd));
    const trains: (number | null)[] = rounds.map((r) => r.trainAucMean);
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < rounds.length; i++) {
      const mv = means[i];
      if (mv !== null) {
        lo = Math.min(lo, mv - stds[i]);
        hi = Math.max(hi, mv + stds[i]);
      }
      const tv = trains[i];
      if (metric === "auc" && tv !== null) {
        lo = Math.min(lo, tv);
        hi = Math.max(hi, tv);
      }
    }
    if (metric === "auc") {
      lo = Math.min(lo, 0.45);
      hi = Math.max(hi, 1);
    }
    const padY = (hi - lo) * 0.08 || 0.05;
    lo -= padY;
    hi += padY;

    const X = (x: number) => pad.l + ((x - x0) / (x1 - x0 || 1)) * w;
    const Y = (y: number) => pad.t + (1 - (y - lo) / (hi - lo || 1)) * h;

    ctx.strokeStyle = "#ece7dc";
    for (let i = 0; i <= 3; i++) {
      const y = pad.t + (h * i) / 3;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + w, y);
      ctx.stroke();
    }

    if (means.every((m) => m !== null)) {
      ctx.fillStyle = "rgba(244,117,33,0.18)";
      ctx.beginPath();
      rounds.forEach((r, i) => {
        const y = Y((means[i] ?? 0) + stds[i]);
        if (i === 0) ctx.moveTo(X(r.trees), y);
        else ctx.lineTo(X(r.trees), y);
      });
      for (let i = rounds.length - 1; i >= 0; i--) {
        ctx.lineTo(X(rounds[i].trees), Y((means[i] ?? 0) - stds[i]));
      }
      ctx.closePath();
      ctx.fill();
    }

    const stroke = (values: (number | null)[], color: string) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      let pen = false;
      values.forEach((v, i) => {
        if (v === null) {
          pen = false;
          return;
        }
        const x = X(xs[i]);
        const y = Y(v);
        if (!pen) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        pen = true;
      });
      ctx.stroke();
    };
    if (metric === "auc") stroke(trains, "#0072B2");
    stroke(means, "#009E73");

    ctx.fillStyle = "#7a7468";
    ctx.font = "10px IBM Plex Sans, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(hi.toFixed(2), pad.l - 4, pad.t + 8);
    ctx.fillText(lo.toFixed(2), pad.l - 4, pad.t + h);
    ctx.textAlign = "center";
    ctx.fillText("trees", pad.l + w / 2, cssH - 6);
    ctx.save();
    ctx.translate(11, pad.t + h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(metric === "auc" ? "ROC-AUC" : "log-loss", 0, 0);
    ctx.restore();
  }, [rounds, metric, height]);

  return <canvas ref={ref} className="line-chart" style={{ width: "100%", height }} />;
}
