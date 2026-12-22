"""Print the model indices of one or more shadow banks as compact ranges, read from code/config_summary.csv.

    python scripts/bank_range.py bank0                         # 0-26
    python scripts/bank_range.py bank0 bank1                   # 0-296 (several banks are merged)
    python scripts/bank_range.py bank1 --where optimizer=adamw  # only the AdamW rows of bank1
"""
import argparse
import csv
import os
import sys


def compact(idx):
    out, start = [], None
    for i, v in enumerate(idx):
        if start is None:
            start = v
        if i + 1 == len(idx) or idx[i + 1] != v + 1:
            out.append(f"{start}-{v}" if v != start else str(v))
            start = None
    return " ".join(out)


p = argparse.ArgumentParser()
p.add_argument("banks", nargs="+")
p.add_argument("--where", action="append", default=[], metavar="COLUMN=VALUE")
a = p.parse_args()
summary = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code", "config_summary.csv")
rows = list(csv.DictReader(open(summary)))
filters = [w.split("=", 1) for w in a.where]
idx = sorted(int(r["model_index"]) for r in rows
             if r["bank"] in a.banks and all(r[k] == v for k, v in filters))
if not idx:
    sys.exit(f"no models for {a.banks} {a.where} (run code/generate_configs.py first)")
print(compact(idx))
