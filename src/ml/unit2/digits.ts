export interface MnistMeta {
  train: number;
  test: number;
  pixels: number;
  trainLabels: number[];
  testLabels: number[];
  licence: string;
  source: string;
}

export interface MnistData {
  meta: MnistMeta;
  train: Uint8Array;
  test: Uint8Array;
}

let cache: MnistData | null = null;

export async function loadMnist(): Promise<MnistData> {
  if (cache) return cache;
  const meta = (await (await fetch("/data/mnist-subset.json")).json()) as MnistMeta;
  const packed = new Uint8Array(await (await fetch("/data/mnist-subset.bin.gz")).arrayBuffer());
  const gzipped = packed.length >= 2 && packed[0] === 0x1f && packed[1] === 0x8b;
  const raw = gzipped
    ? new Uint8Array(await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer())
    : packed;
  const trainBytes = meta.train * meta.pixels;
  cache = {
    meta,
    train: raw.subarray(0, trainBytes),
    test: raw.subarray(trainBytes),
  };
  return cache;
}

export function imageAt(block: Uint8Array, index: number, pixels: number): Float32Array {
  const out = new Float32Array(pixels);
  const start = index * pixels;
  for (let i = 0; i < pixels; i++) out[i] = block[start + i] / 255;
  return out;
}

export function knnDigit(query: Float32Array, train: Uint8Array, labels: number[], pixels: number, stored: number, k: number): { pred: number; votes: number[]; neighbours: { index: number; dist: number; label: number }[] } {
  const best: { d: number; index: number; label: number }[] = [];
  const n = Math.min(stored, labels.length);
  for (let i = 0; i < n; i++) {
    let d = 0;
    const start = i * pixels;
    for (let p = 0; p < pixels; p++) {
      const diff = query[p] - train[start + p] / 255;
      d += diff * diff;
    }
    const item = { d, index: i, label: labels[i] };
    if (best.length < k) best.push(item);
    else {
      let worst = 0;
      for (let b = 1; b < best.length; b++) if (best[b].d > best[worst].d) worst = b;
      if (item.d < best[worst].d) best[worst] = item;
    }
  }
  best.sort((a, b) => a.d - b.d);
  const votes = Array(10).fill(0);
  for (const item of best) votes[item.label]++;
  let pred = 0;
  for (let d = 1; d < 10; d++) if (votes[d] > votes[pred]) pred = d;
  return { pred, votes, neighbours: best.map((item) => ({ index: item.index, dist: Math.sqrt(item.d), label: item.label })) };
}
