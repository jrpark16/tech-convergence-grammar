"""Build era-cut rollback splits on the full-history network."""

from __future__ import annotations

import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from transfer_v1 import rollback_split_v2  # noqa: E402

OUT_ROOT = os.path.join(ROOT, "output", "graphs")


def main():
    edges = pd.read_csv(
        os.path.join(OUT_ROOT, "full_cpc_hist", "edges_yearly.csv"))
    print(f"[{time.strftime('%H:%M:%S')}] hist edges: {len(edges):,}, "
          f"years {edges['year'].min()}-{edges['year'].max()}", flush=True)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuts", default="2012,1985,1995,2005")
    a = ap.parse_args()
    for c in (int(x) for x in a.cuts.split(",")):
        if c == 2012:
            print(rollback_split_v2(edges, "full_cpc_hist_v2", OUT_ROOT,
                                    cut=2012, val_until=2015,
                                    test_until=2018))
        else:
            print(rollback_split_v2(edges, f"full_cpc_hist_cut{c}",
                                    OUT_ROOT, cut=c, val_until=c + 3,
                                    test_until=c + 6))
    print("done", flush=True)


if __name__ == "__main__":
    main()
