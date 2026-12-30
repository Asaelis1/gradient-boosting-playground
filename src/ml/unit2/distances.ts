export function euclidean(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += (a[i] - b[i]) ** 2;
  return Math.sqrt(sum);
}

export function manhattan(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += Math.abs(a[i] - b[i]);
  return sum;
}

export function chebyshev(a: number[], b: number[]): number {
  let max = 0;
  for (let i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i] - b[i]));
  return max;
}

export function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom === 0 ? 0 : dot / denom;
}

export function hamming(a: Array<string | number>, b: Array<string | number>): number {
  let miss = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) miss++;
  return a.length ? miss / a.length : 0;
}

export function gower(
  a: { age: number; color: string; married: string },
  b: { age: number; color: string; married: string },
  ageRange: number,
): number {
  const age = ageRange === 0 ? 0 : Math.abs(a.age - b.age) / ageRange;
  const color = a.color === b.color ? 0 : 1;
  const married = a.married === b.married ? 0 : 1;
  return (age + color + married) / 3;
}

export const LECTURE = [
  { name: "Michael", age: 30, income: 105, children: 4, response: "Yes" },
  { name: "Andrea", age: 35, income: 200, children: 1, response: "No" },
  { name: "Ester", age: 65, income: 450, children: 3, response: "No" },
  { name: "David", age: 66, income: 120, children: 3, response: "No" },
  { name: "Amit", age: 23, income: 50, children: 0, response: "Yes" },
];

export const JOHN = { name: "John", age: 31, income: 100, children: 2 };

export const MIXED = [
  { name: "A", age: 20, color: "Red", married: "Yes" },
  { name: "B", age: 40, color: "Blue", married: "Yes" },
  { name: "C", age: 80, color: "Blue", married: "No" },
];

export function lectureVector(row: { age: number; income: number; children: number }): number[] {
  return [row.age, row.income, row.children];
}

export function divideByMax(rows: number[][]): number[][] {
  const d = rows[0]?.length ?? 0;
  const max = Array(d).fill(0);
  for (const row of rows) for (let j = 0; j < d; j++) max[j] = Math.max(max[j], row[j]);
  return rows.map((row) => row.map((v, j) => (max[j] === 0 ? 0 : v / max[j])));
}

export function standardiseRows(rows: number[][]): number[][] {
  const d = rows[0]?.length ?? 0;
  const mean = Array(d).fill(0);
  const sd = Array(d).fill(0);
  for (const row of rows) for (let j = 0; j < d; j++) mean[j] += row[j];
  for (let j = 0; j < d; j++) mean[j] /= rows.length || 1;
  for (const row of rows) for (let j = 0; j < d; j++) sd[j] += (row[j] - mean[j]) ** 2;
  for (let j = 0; j < d; j++) sd[j] = Math.sqrt(sd[j] / (rows.length || 1)) || 1;
  return rows.map((row) => row.map((v, j) => (v - mean[j]) / sd[j]));
}
