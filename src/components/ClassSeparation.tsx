import { useEffect, useRef } from "react";

interface Props {
  yTest: number[];
  testProb: number[];
  threshold: number;
  trees: number;
  height?: number;
}

function histogram(probs: number[], bins: number): number[] {
  const counts = new Array<number>(bins).fill(0);
  for (const p of probs) {
    const i = Math.max(0, Math.min(bins - 1, Math.floor(p * bins)));
    counts[i]++;
  }
  const n = Math.max(1, probs.length);
  return counts.map((c) => c / n);
}

function smooth(values: number[]): number[] {
  return values.map((v, i) => {
    const a = values[i - 1] ?? v;
    const b = values[i + 1] ?? v;
    return 0.25 * a + 0.5 * v + 0.25 * b;
  });
}

export function ClassSeparation({ yTest, testProb, threshold, trees, height = 150 }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = canvas.clientWidth || 420;
    const cssH = height;
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, cssW, cssH);

    const pad = { l: 34, r: 10, t: 10, b: 24 };
    const w = cssW - pad.l - pad.r;
    const h = cssH - pad.t - pad.b;
    const bins = 28;
    const no: number[] = [];
    const yes: number[] = [];
    for (let i = 0; i < yTest.length; i++) {
      if (yTest[i] === 1) yes.push(testProb[i] ?? 0);
      else no.push(testProb[i] ?? 0);
    }
    const noH = smooth(histogram(no, bins));
    const yesH = smooth(histogram(yes, bins));
    const peak = Math.max(0.04, ...noH, ...yesH);

    const X = (p: number) => pad.l + p * w;
    const Y = (v: number) => pad.t + (1 - v / peak) * h;

    ctx.strokeStyle = "#ece7dc";
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t);
    ctx.lineTo(pad.l, pad.t + h);
    ctx.lineTo(pad.l + w, pad.t + h);
    ctx.stroke();

    const draw = (hist: number[], color: string, fill: string) => {
      ctx.beginPath();
      hist.forEach((v, i) => {
        const x = X((i + 0.5) / bins);
        const y = Y(v);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.lineTo(X(1), pad.t + h);
      ctx.lineTo(X(0), pad.t + h);
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
    };
    draw(noH, "#0877bd", "rgba(8,119,189,0.18)");
    draw(yesH, "#f47521", "rgba(244,117,33,0.20)");

    ctx.strokeStyle = "#2b2a27";
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(X(threshold), pad.t);
    ctx.lineTo(X(threshold), pad.t + h);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = "#7a7468";
    ctx.font = "10px IBM Plex Sans, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("0", pad.l, cssH - 8);
    ctx.fillText("1", pad.l + w, cssH - 8);
    ctx.fillText(`P(subscribe) · trees ${trees}`, pad.l + w / 2, cssH - 8);
  }, [yTest, testProb, threshold, trees, height]);

  return (
    <div>
      <canvas ref={ref} className="line-chart" style={{ width: "100%", height }} />
      <div className="legend-inline">
        <span className="swatch blue" /> No / y = 0 <span className="swatch orange" /> Yes / y = 1
        <span className="swatch ink" /> profit threshold {threshold.toFixed(3)}
      </div>
    </div>
  );
}
