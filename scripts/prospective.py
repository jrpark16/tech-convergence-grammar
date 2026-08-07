"""Prospective validation: cutoff 2018, realization 2021-2023, including full candidate-space top-K screening."""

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
    rollback_split_v2, load_domain, train_domain, evaluate,
    structural_features, _norm_adj)

OUT_ROOT = os.path.join(ROOT, "output", "graphs")
RES = os.path.join(ROOT, "output", "results")
SEEDS = [42, 43, 44]
EPOCHS = 300
KS = [100, 500, 1000, 5000]
MIN_SUPPORT = 3


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def realized_pairs(edges: pd.DataFrame, idx: dict,
                   y0: int, y1: int, train_pairs: set) -> set:
    fut = (edges[(edges["year"] >= y0) & (edges["year"] <= y1)]
           .groupby(["src", "dst"], as_index=False)["weight"].sum())
    fut = fut[fut["weight"] >= MIN_SUPPORT]
    out = set()
    for s, d, _ in fut.itertuples(index=False):
        if s in idx and d in idx:
            p = (min(idx[s], idx[d]), max(idx[s], idx[d]))
            if p not in train_pairs:
                out.add(p)
    return out


def topk_from_scores(S: sp.csr_matrix, A: sp.csr_matrix, k_max: int):
    """  training· excluded  k_max ."""
    S = sp.triu(S.tocsr(), k=1).tocoo()
    mask = np.asarray(A[S.row, S.col]).ravel() == 0
    r, c, v = S.row[mask], S.col[mask], S.data[mask]
    if len(v) <= k_max:
        o = np.argsort(-v)
    else:
        part = np.argpartition(-v, k_max)[:k_max]
        o = part[np.argsort(-v[part])]
    return list(zip(r[o], c[o]))


def main():
    os.makedirs(RES, exist_ok=True)
    edges = pd.read_csv(
        os.path.join(OUT_ROOT, "full_cpc_hist", "edges_yearly.csv"))
    if not os.path.isdir(os.path.join(OUT_ROOT, "full_cpc_hist_cut2018")):
        log("cut 2018 split ")
        print(rollback_split_v2(edges, "full_cpc_hist_cut2018", OUT_ROOT,
                                cut=2018, val_until=2020, test_until=2023))
    g = load_domain(OUT_ROOT, "full_cpc_hist_cut2018")
    n = g["n"]
    A = g["A"].tocsr()
    Au = sp.triu(A, k=1).tocoo()
    train_pairs = set(zip(Au.row, Au.col))
    log(f"train graph n={n:,}, pairs={len(train_pairs):,}")

    realized = realized_pairs(edges, g["idx"], 2019, 2023, train_pairs)
    n_cand = n * (n - 1) // 2 - len(train_pairs)
    base_rate = len(realized) / n_cand
    log(f"realized 2019-23 new pairs: {len(realized):,} "
        f"(base rate {base_rate:.5f})")

    deg = np.asarray(A.sum(1)).ravel()
    CN = (A @ A).astype(np.float32)
    inv = sp.diags((1.0 / np.log(np.maximum(deg, 2))).astype(np.float32))
    AAm = (A @ inv @ A).astype(np.float32)
    heur_rows = []
    for name, S in [("CN", CN), ("AA", AAm)]:
        top = topk_from_scores(S, A, max(KS))
        for K in KS:
            hits = sum(1 for p in top[:K] if p in realized)
            heur_rows.append({"model": name, "K": K, "precision": hits / K})
        log(f"  {name} P@100={heur_rows[-4]['precision']:.3f}")
    del CN, AAm

    x = torch.tensor(structural_features(A))
    P = _norm_adj(A)
    rows = [dict(r) for r in heur_rows]
    auc_rows = []
    for seed in SEEDS:
        m = train_domain(g, epochs=EPOCHS, seed=seed)
        r_auc = evaluate(m, g, "test")
        auc_rows.append({"seed": seed, "test_AUC": r_auc["auc"],
                         "test_AP": r_auc["ap"]})
        log(f"seed={seed}: 2021-23 test AUC={r_auc['auc']:.4f}")
        with torch.no_grad():
            h = m.encode(x, P)
            scores = np.full((0,), 0.0)
            top_heap: list[tuple[float, int, int]] = []
            import heapq
            batch = 2_000_000
            iu, ju = np.triu_indices(n, k=1)
            for s0 in range(0, len(iu), batch):
                pi = iu[s0:s0 + batch]
                pj = ju[s0:s0 + batch]
                keep = np.asarray(A[pi, pj]).ravel() == 0
                pi, pj = pi[keep], pj[keep]
                if len(pi) == 0:
                    continue
                sc = m.score(h, torch.tensor(
                    np.c_[pi, pj], dtype=torch.long)).numpy()
                kk = min(max(KS), len(sc))
                part = np.argpartition(-sc, kk - 1)[:kk]
                for t in part:
                    heapq.heappush(top_heap,
                                   (float(sc[t]), int(pi[t]), int(pj[t])))
                    if len(top_heap) > max(KS):
                        heapq.heappop(top_heap)
            top = [(i, j) for _, i, j in
                   sorted(top_heap, key=lambda z: -z[0])]
        for K in KS:
            hits = sum(1 for p in top[:K] if p in realized)
            rows.append({"model": f"GFM_seed{seed}", "K": K,
                         "precision": hits / K})
        log(f"  GFM seed={seed} P@100="
            f"{[r for r in rows if r['model']==f'GFM_seed{seed}'][0]['precision']:.3f}")

    for K in KS:
        rows.append({"model": "random_base", "K": K, "precision": base_rate})
    pd.DataFrame(rows).to_csv(f"{RES}/prospective_topk.csv", index=False,
                              encoding="utf-8-sig")
    pd.DataFrame(auc_rows).to_csv(f"{RES}/prospective_auc.csv", index=False,
                                  encoding="utf-8-sig")
    log("done")


if __name__ == "__main__":
    main()
