"""Hybrid screening test: re-ranking common-neighbour candidate pools with the pre-trained model."""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from transfer_v1 import (  # noqa: E402
    load_domain, train_domain, structural_features, _norm_adj)
from prospective import realized_pairs, topk_from_scores  # noqa: E402

OUT_ROOT = os.path.join(ROOT, "output", "graphs")
RES = os.path.join(ROOT, "output", "results")
SEEDS = [42, 43, 44]
KS = [100, 500, 1000]
POOL = 20000


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    edges = pd.read_csv(
        os.path.join(OUT_ROOT, "full_cpc_hist", "edges_yearly.csv"))
    g = load_domain(OUT_ROOT, "full_cpc_hist_cut2018")
    A = g["A"].tocsr()
    Au = sp.triu(A, k=1).tocoo()
    train_pairs = set(zip(Au.row, Au.col))
    realized = realized_pairs(edges, g["idx"], 2019, 2023, train_pairs)
    log(f"realized: {len(realized):,}")

    CN = (A @ A).astype(np.float32)
    pool = topk_from_scores(CN, A, POOL)
    pool_arr = np.array(pool, dtype=int)
    log(f"CN pool={len(pool):,}, realized in pool="
        f"{sum(1 for p in pool if p in realized):,}")

    x = torch.tensor(structural_features(A))
    P = _norm_adj(A)
    rows = []
    for seed in SEEDS:
        m = train_domain(g, epochs=300, seed=seed)
        with torch.no_grad():
            h = m.encode(x, P)
            sc = m.score(h, torch.tensor(pool_arr,
                                         dtype=torch.long)).numpy()
        order = np.argsort(-sc)
        ranked = [tuple(pool_arr[i]) for i in order]
        for K in KS:
            hits = sum(1 for p in ranked[:K] if p in realized)
            rows.append({"model": f"hybrid_CN{POOL}_GFM_seed{seed}",
                         "K": K, "precision": hits / K})
        log(f"seed={seed}: hybrid P@100="
            f"{rows[-3]['precision']:.3f} P@500={rows[-2]['precision']:.3f}")

    pd.DataFrame(rows).to_csv(f"{RES}/prospective_hybrid.csv", index=False,
                              encoding="utf-8-sig")
    log("done")


if __name__ == "__main__":
    main()
