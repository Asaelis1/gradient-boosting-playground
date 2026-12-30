export function creditCost(y: ArrayLike<number>, prob: ArrayLike<number>, threshold: number, costFn: number, costFp: number): { cost: number; fn: number; fp: number; tn: number; tp: number } {
  let fn = 0;
  let fp = 0;
  let tn = 0;
  let tp = 0;
  for (let i = 0; i < y.length; i++) {
    const refuse = prob[i] >= threshold;
    if (y[i] === 1 && refuse) tp++;
    else if (y[i] === 1) fn++;
    else if (refuse) fp++;
    else tn++;
  }
  return { cost: fn * costFn + fp * costFp, fn, fp, tn, tp };
}

export function cheapestThreshold(y: ArrayLike<number>, prob: ArrayLike<number>, costFn: number, costFp: number): { threshold: number; cost: number } {
  let bestT = 0.02;
  let best = Infinity;
  for (let i = 0; i < 200; i++) {
    const t = 0.02 + (0.95 - 0.02) * (i / 199);
    const { cost } = creditCost(y, prob, t, costFn, costFp);
    if (cost < best) {
      best = cost;
      bestT = t;
    }
  }
  return { threshold: bestT, cost: best };
}

export function nt(amount: number): string {
  return `NT$ ${Math.round(amount).toLocaleString("en-US")}`;
}
