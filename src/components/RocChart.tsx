import { useEffect, useRef } from "react";
import { policyLabel } from "../ml/metrics";
import type { DecisionPolicy, RocPoint } from "../types";

interface Props {
  train: RocPoint[];
  test: RocPoint[];
  trainAuc: number | null;
  testAuc: number | null;
  operating: { fpr: number; tpr: number } | null;
  policy: DecisionPolicy;
  height?: number;
}

export function RocChart({ train, test, trainAuc, testAuc, operating, policy, height = 240 }: Props) {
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

    const pad = { l: 36, r: 14, t: 14, b: 32 };
    const w = cssW - pad.l - pad.r;
    const h = cssH - pad.t - pad.b;
    const X = (fpr: number) => pad.l + fpr * w;
    const Y = (tpr: number) => pad.t + (1 - tpr) * h;

    ctx.strokeStyle = "#ece7dc";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const t = i / 4;
      ctx.beginPath();
      ctx.moveTo(X(t), pad.t);
      ctx.lineTo(X(t), pad.t + h);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(pad.l, Y(t));
      ctx.lineTo(pad.l + w, Y(t));
      ctx.stroke();
    }

    ctx.strokeStyle = "#cfc6b6";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(X(0), Y(0));
    ctx.lineTo(X(1), Y(1));
    ctx.stroke();
    ctx.setLineDash([]);

    const draw = (points: RocPoint[], color: string) => {
      if (points.length === 0) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      points.forEach((p, i) => {
        if (i === 0) ctx.moveTo(X(p.fpr), Y(p.tpr));
        else ctx.lineTo(X(p.fpr), Y(p.tpr));
      });
      ctx.stroke();
    };
    draw(train, "#0877bd");
    draw(test, "#f47521");

    if (operating) {
      ctx.fillStyle = "#2b2a27";
      ctx.beginPath();
      ctx.arc(X(operating.fpr), Y(operating.tpr), 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    ctx.fillStyle = "#7a7468";
    ctx.font = "10px IBM Plex Sans, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText("1", pad.l - 6, pad.t + 4);
    ctx.fillText("0", pad.l - 6, pad.t + h + 3);
    ctx.textAlign = "left";
    ctx.fillText("0", pad.l, cssH - 10);
    ctx.textAlign = "right";
    ctx.fillText("1", pad.l + w, cssH - 10);
    ctx.textAlign = "center";
    ctx.fillText("FPR", pad.l + w / 2, cssH - 10);
    ctx.save();
    ctx.translate(12, pad.t + h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("TPR", 0, 0);
    ctx.restore();
  }, [train, test, operating, height]);

  return (
    <div>
      <canvas ref={ref} className="line-chart" style={{ width: "100%", height }} />
      <div className="legend-inline">
        <span className="swatch blue" /> train ROC · AUC {trainAuc === null ? "N/A (1 class)" : trainAuc.toFixed(3)}
        <span className="swatch orange" /> test ROC · AUC {testAuc === null ? "N/A (1 class)" : testAuc.toFixed(3)}
        <span className="swatch ink" /> operating point at {policyLabel(policy, 3)}
        {operating ? ` · FPR ${operating.fpr.toFixed(3)}, TPR ${operating.tpr.toFixed(3)}` : ""}
      </div>
    </div>
  );
}
