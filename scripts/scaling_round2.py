"""Section-scaling curves under three section orderings."""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from transfer_v1 import load_domain, train_domain, evaluate  # noqa: E402

OUT_ROOT = os.path.join(ROOT, "output", "graphs")
RES = os.path.join(ROOT, "output", "results")
ORDERS = {
    "desc": ["H", "G", "B", "A", "C", "F", "Y", "E", "D"],
    "perm1": ["C", "A", "H", "F", "D", "G", "Y", "B", "E"],
    "perm2": ["B", "F", "G", "E", "A", "Y", "C", "H", "D"],
}
SEEDS = [42, 43, 44]
EPOCHS = 300


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def section_subgraph(g_full, sections):
    import scipy.sparse  # noqa: F401
    inv = {i: n for n, i in g_full["idx"].items()}
    keep = np.array([inv[i][0] in sections for i in range(g_full["n"])])
    A = g_full["A"].tocsr()[keep][:, keep]
    z = np.zeros((0, 2), dtype=int)
    return {"label": "+".join(sections), "A": A.tocsr(),
            "n": int(keep.sum()), "idx": {}, "_cache": {},
            "val_pos": z, "val_neg": z, "test_pos": z, "test_neg": z}


def main():
    os.makedirs(RES, exist_ok=True)
    g_full = load_domain(OUT_ROOT, "full_cpc_v2")
    doms = {x[4:]: load_domain(OUT_ROOT, x)
            for x in sorted(os.listdir(OUT_ROOT)) if x.startswith("dom_")}
    rows = []
    for oname, order in ORDERS.items():
        for k in range(1, len(order) + 1):
            secs = order[:k]
            g_sub = section_subgraph(g_full, secs)
            n_edges = int(g_sub["A"].nnz // 2)
            for seed in SEEDS:
                t0 = time.time()
                m = train_domain(g_sub, epochs=EPOCHS, seed=seed)
                mean_auc = float(np.mean(
                    [evaluate(m, g, "test")["auc"] for g in doms.values()]))
                rows.append({"order": oname, "k": k,
                             "sections": "".join(secs),
                             "n_train_edges": n_edges, "seed": seed,
                             "mean_domain_AUC": mean_auc})
                log(f"{oname} k={k} ({''.join(secs)}) seed={seed}: "
                    f"{mean_auc:.4f} ({time.time()-t0:.0f}s)")
            pd.DataFrame(rows).to_csv(f"{RES}/e4r2_raw.csv", index=False,
                                      encoding="utf-8-sig")

    raw = pd.DataFrame(rows)
    agg = (raw.groupby(["order", "k", "sections"])
           .agg(n_train_edges=("n_train_edges", "first"),
                mean_domain_AUC=("mean_domain_AUC", "mean"),
                sd=("mean_domain_AUC", "std"))
           .reset_index())
    agg.to_csv(f"{RES}/e4r2_summary.csv", index=False, encoding="utf-8-sig")
    print(agg.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
