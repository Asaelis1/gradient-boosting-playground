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

/** Exact policy search over observed scores, plus approve-all and refuse-all. */
export function cheapestThreshold(y: ArrayLike<number>, prob: ArrayLike<number>, costFn: number, costFp: number): { threshold: number; cost: number; policy: string } {
  const scores = Array.from({ length: prob.length }, (_, i) => prob[i]).filter((value) => Number.isFinite(value));
  const unique = [...new Set(scores)].sort((a, b) => a - b);
  const candidates: { threshold: number; policy: string }[] = [
    { threshold: Number.POSITIVE_INFINITY, policy: "approve-all" },
    { threshold: Number.NEGATIVE_INFINITY, policy: "refuse-all" },
  ];
  for (const score of unique) candidates.push({ threshold: score, policy: "score" });
  let best = { threshold: Number.POSITIVE_INFINITY, cost: Infinity, policy: "approve-all" };
  for (const candidate of candidates) {
    const { cost } = creditCost(y, prob, candidate.threshold, costFn, costFp);
    if (cost < best.cost || (cost === best.cost && candidate.policy === "approve-all")) {
      best = { threshold: candidate.threshold, cost, policy: candidate.policy };
    }
  }
  if (!Number.isFinite(best.threshold)) {
    best.threshold = best.policy === "refuse-all" ? 0 : 1;
  }
  return best;
}

export function nt(amount: number): string {
  return `NT$ ${Math.round(amount).toLocaleString("en-US")}`;
}
