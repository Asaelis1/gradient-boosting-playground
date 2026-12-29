import type { BankRow, CompactDatasetFile, DatasetFile } from "../types";

/** Unpack compact columnar JSON (45,211 rows) into immutable BankRow[] records. */
export function unpackCompactDataset(file: CompactDatasetFile): DatasetFile {
  const n = file.fullRows;
  const { dicts, cols } = file;
  const rows: BankRow[] = new Array(n);

  const age = cols.age;
  const balance = cols.balance;
  const day = cols.day;
  const duration = cols.duration;
  const campaign = cols.campaign;
  const pdays = cols.pdays;
  const previous = cols.previous;
  const year = cols.year;
  const y = cols.y;

  const jobC = cols.job, jobD = dicts.job;
  const marC = cols.marital, marD = dicts.marital;
  const eduC = cols.education, eduD = dicts.education;
  const defC = cols.default, defD = dicts.default;
  const houC = cols.housing, houD = dicts.housing;
  const loaC = cols.loan, loaD = dicts.loan;
  const conC = cols.contact, conD = dicts.contact;
  const monC = cols.month, monD = dicts.month;
  const pouC = cols.poutcome, pouD = dicts.poutcome;

  for (let i = 0; i < n; i++) {
    rows[i] = {
      i,
      age: age[i],
      job: jobD[jobC[i]],
      marital: marD[marC[i]],
      education: eduD[eduC[i]],
      default: defD[defC[i]],
      balance: balance[i],
      housing: houD[houC[i]],
      loan: loaD[loaC[i]],
      contact: conD[conC[i]],
      day: day[i],
      month: monD[monC[i]],
      duration: duration[i],
      campaign: campaign[i],
      pdays: pdays[i],
      previous: previous[i],
      poutcome: pouD[pouC[i]],
      year: year[i],
      y: y[i] === 1 ? 1 : 0,
    };
  }

  return {
    source: file.source,
    url: file.url,
    fullRows: file.fullRows,
    fullSubscribeRate: file.fullSubscribeRate,
    fullYearCounts: file.fullYearCounts,
    fullYearRates: file.fullYearRates,
    sampleRows: n,
    sampleSubscribeRate: file.fullSubscribeRate,
    note: file.note,
    rows,
  };
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Deterministic stratified subsample by (year, y), re-sorted by original index i.
 * Preserves both the 11.7% positive rate and the 2008/2009/2010 chronological structure.
 */
export function stratifiedSample(rows: BankRow[], targetN: number, seed = 1): BankRow[] {
  const fullN = rows.length;
  if (targetN >= fullN) return rows.slice();
  const clamped = Math.max(500, Math.min(fullN, Math.round(targetN)));

  const groups = new Map<string, BankRow[]>();
  for (const row of rows) {
    const key = `${row.year}_${row.y}`;
    let arr = groups.get(key);
    if (!arr) {
      arr = [];
      groups.set(key, arr);
    }
    arr.push(row);
  }

  const keys = Array.from(groups.keys()).sort();
  const rng = mulberry32(seed);
  const picked: BankRow[] = [];

  for (const key of keys) {
    const group = groups.get(key)!;
    const take = Math.min(group.length, Math.max(12, Math.round((clamped * group.length) / fullN)));
    // Partial Fisher-Yates shuffle on a shallow copy
    const copy = group.slice();
    for (let i = 0; i < take; i++) {
      const j = i + Math.floor(rng() * (copy.length - i));
      const tmp = copy[i];
      copy[i] = copy[j];
      copy[j] = tmp;
      picked.push(copy[i]);
    }
  }

  picked.sort((a, b) => a.i - b.i);
  return picked;
}
