#!/usr/bin/env python3
"""Build a compact, stratified, chronologically ordered Bank Marketing sample.

Year is reconstructed on the full 45,211-row file (row order is date order),
then rows are sampled within (year, y) strata and re-sorted by original index
so the 2008 / 2009 / 2010 structure is preserved.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
TARGET_N = 5200
SEED = 1

ROOT = Path(__file__).resolve().parents[1]
SRC = Path("/tmp/bankdata/bank-full.csv")
OUT = ROOT / "public" / "data" / "bank-sample.json"


def reconstruct_years(rows: list[dict]) -> None:
    year = 2008
    prev = None
    for row in rows:
        month = MONTHS.index(row["month"]) + 1
        if prev is not None and month < prev:
            year += 1
        row["year"] = year
        prev = month


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"missing {SRC}")

    rows: list[dict] = []
    with SRC.open(newline="") as fh:
        reader = csv.DictReader(fh, delimiter=";")
        for i, raw in enumerate(reader):
            rows.append(
                {
                    "i": i,
                    "age": int(raw["age"]),
                    "job": raw["job"],
                    "marital": raw["marital"],
                    "education": raw["education"],
                    "default": raw["default"],
                    "balance": int(raw["balance"]),
                    "housing": raw["housing"],
                    "loan": raw["loan"],
                    "contact": raw["contact"],
                    "day": int(raw["day"]),
                    "month": raw["month"],
                    "duration": int(raw["duration"]),
                    "campaign": int(raw["campaign"]),
                    "pdays": int(raw["pdays"]),
                    "previous": int(raw["previous"]),
                    "poutcome": raw["poutcome"],
                    "y": 1 if raw["y"] == "yes" else 0,
                }
            )

    reconstruct_years(rows)
    full_n = len(rows)
    full_rate = sum(r["y"] for r in rows) / full_n
    year_counts = Counter(r["year"] for r in rows)
    year_rates = {
        y: sum(r["y"] for r in rows if r["year"] == y) / year_counts[y] for y in sorted(year_counts)
    }

    groups: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["year"], row["y"])].append(row)

    rng = random.Random(SEED)
    sample: list[dict] = []
    for key, group in groups.items():
        n = max(12, round(TARGET_N * len(group) / full_n))
        n = min(n, len(group))
        sample.extend(rng.sample(group, n))
    sample.sort(key=lambda r: r["i"])

    payload = {
        "source": "UCI Bank Marketing, bank-full.csv (Moro, Cortez & Rita; CC BY 4.0)",
        "url": "https://archive.ics.uci.edu/dataset/222/bank+marketing",
        "fullRows": full_n,
        "fullSubscribeRate": round(full_rate, 6),
        "fullYearCounts": {str(k): int(v) for k, v in year_counts.items()},
        "fullYearRates": {str(k): round(v, 6) for k, v in year_rates.items()},
        "sampleRows": len(sample),
        "sampleSubscribeRate": round(sum(r["y"] for r in sample) / len(sample), 6),
        "note": "Stratified by reconstructed year and subscription label; original chronological order preserved.",
        "rows": sample,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {OUT}  rows={len(sample)}  bytes={OUT.stat().st_size}")
    print("sample years", Counter(r["year"] for r in sample))
    print("sample subscribe", payload["sampleSubscribeRate"])
    for y in (2008, 2009, 2010):
        sub = [r for r in sample if r["year"] == y]
        print(y, len(sub), round(sum(r["y"] for r in sub) / len(sub), 3))


if __name__ == "__main__":
    main()
