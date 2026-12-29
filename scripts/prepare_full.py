#!/usr/bin/env python3
"""Build a compact columnar JSON of the full 45,211-row UCI Bank Marketing dataset.

Reconstructs year (2008 / 2009 / 2010) from the chronological month sequence,
and encodes categorical columns via compact string dictionaries so the full
45,211-row dataset stays lightweight for static hosting.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
CAT_COLS = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
NUM_COLS = ["age", "balance", "day", "duration", "campaign", "pdays", "previous", "year", "y"]

ROOT = Path(__file__).resolve().parents[1]
SRC = Path("/tmp/bankdata/bank-full.csv")
OUT = ROOT / "public" / "data" / "bank-full.json"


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
        str(y): round(sum(r["y"] for r in rows if r["year"] == y) / year_counts[y], 6)
        for y in sorted(year_counts)
    }

    dicts: dict[str, list[str]] = {}
    cols: dict[str, list[int]] = {}
    for col in CAT_COLS:
        levels = sorted({r[col] for r in rows})
        idx_map = {lvl: idx for idx, lvl in enumerate(levels)}
        dicts[col] = levels
        cols[col] = [idx_map[r[col]] for r in rows]

    for col in NUM_COLS:
        cols[col] = [r[col] for r in rows]

    payload = {
        "format": "columnar-v1",
        "source": "UCI Bank Marketing, bank-full.csv (Moro, Cortez & Rita; CC BY 4.0)",
        "url": "https://archive.ics.uci.edu/dataset/222/bank+marketing",
        "fullRows": full_n,
        "fullSubscribeRate": round(full_rate, 6),
        "fullYearCounts": {str(k): int(v) for k, v in sorted(year_counts.items())},
        "fullYearRates": year_rates,
        "note": "Full 45,211-row chronological UCI Bank Marketing dataset with reconstructed year (2008-2010).",
        "dicts": dicts,
        "cols": cols,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {OUT}  rows={full_n}  bytes={OUT.stat().st_size}")
    print("year_counts:", payload["fullYearCounts"])
    print("year_rates:", payload["fullYearRates"])
    print("full_rate:", payload["fullSubscribeRate"])


if __name__ == "__main__":
    main()
