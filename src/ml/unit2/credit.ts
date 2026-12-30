import type { CreditTable } from "./live";

export interface CreditFile extends CreditTable {
  source: string;
  licence: string;
  defaultRate: number;
}

let cache: CreditFile | null = null;

export async function loadCredit(): Promise<CreditFile> {
  if (cache) return cache;
  const response = await fetch("/data/credit-default.json");
  if (!response.ok) throw new Error("Could not load the credit file");
  cache = (await response.json()) as CreditFile;
  return cache;
}

export function featureRow(table: CreditTable, index: number): number[] {
  return table.features.map((name) => table.cols[name][index]);
}

export function matrixOf(table: CreditTable, idx: number[]): number[][] {
  return idx.map((i) => featureRow(table, i));
}

export function sampleIndices(n: number, size: number, seed = 1): number[] {
  const idx = Array.from({ length: n }, (_, i) => i);
  let state = seed >>> 0;
  const rand = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (let i = idx.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  return idx.slice(0, Math.min(size, n)).sort((a, b) => a - b);
}
