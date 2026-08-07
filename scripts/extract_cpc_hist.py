"""Extract the full-history (1976+) patent-CPC assignment table from the PatentsView g_cpc_current bulk file."""

from __future__ import annotations

import glob
import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from build_full_cpc_graph import load_year_map  # noqa: E402

PV_DIR = os.path.join(ROOT, "data", "patentsview")
OUT = os.path.join(ROOT, "data", "cpc_hist.csv")


def find_tsv() -> str:
    cands = glob.glob(os.path.join(PV_DIR, "g_cpc_current.tsv", "*.tsv")) \
        or glob.glob(os.path.join(PV_DIR, "g_cpc_current.tsv"))
    for c in cands:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError("g_cpc_current tsv not found")


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    keep_ids = set(load_year_map().index)
    print(f"keep ids: {len(keep_ids):,}", flush=True)

    path = find_tsv()
    first, n, t0 = True, 0, time.time()
    for chunk in pd.read_csv(path, sep="\t", chunksize=2_000_000,
                             usecols=["patent_id", "cpc_group"],
                             dtype="string"):
        sub = chunk[chunk["patent_id"].isin(keep_ids)]
        out = pd.DataFrame({
            "appln_id": sub["patent_id"],
            "cpc_code": sub["cpc_group"].str.replace(" ", "", regex=False)})
        out.to_csv(OUT, index=False, mode="w" if first else "a",
                   header=first)
        n += len(out)
        first = False
        print(f"  {n:,} rows ({time.time()-t0:.0f}s)", flush=True)
    print(f"done: {n:,} rows → {OUT}", flush=True)


if __name__ == "__main__":
    main()
