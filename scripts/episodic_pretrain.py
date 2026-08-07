"""Episodic pre-training on random-walk subgraphs of the full network."""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from transfer_v1 import (  # noqa: E402
    SAGE, load_domain, evaluate, structural_features, _norm_adj)

OUT_ROOT = os.path.join(ROOT, "output", "graphs")
RES = os.path.join(ROOT, "output", "results")
N_SUB = 30
STEPS = 3000
SEEDS = [42, 43, 44]
SUP_FRAC = 0.15


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rw_subgraph(A: sp.csr_matrix, rng, n_target: int) -> np.ndarray:
    """ n_target   (  0.15)."""
    n = A.shape[0]
    start = rng.integers(0, n)
    seen, cur = {start}, start
    guard = 0
    while len(seen) < n_target and guard < n_target * 60:
        guard += 1
        nbrs = A[cur].indices
        if len(nbrs) == 0 or rng.random() < 0.15:
            cur = (rng.choice(list(seen)) if rng.random() < 0.5
                   else rng.integers(0, n))
            continue
        cur = int(rng.choice(nbrs))
        seen.add(cur)
    return np.fromiter(seen, dtype=int)


def prep_episode(A_sub: sp.csr_matrix, rng) -> dict | None:
    """subgraphs  training  (··)  ."""
    coo = A_sub.tocoo()
    up = coo.row < coo.col
    er, ec = coo.row[up], coo.col[up]
    m = len(er)
    if m < 200:
        return None
    perm = rng.permutation(m)
    n_sup = max(1, int(m * SUP_FRAC))
    sup, mp = perm[:n_sup], perm[n_sup:]
    n = A_sub.shape[0]
    A_mp = sp.coo_matrix((np.ones(len(mp)), (er[mp], ec[mp])), shape=(n, n))
    A_mp = ((A_mp + A_mp.T) > 0).astype(np.float32).tocsr()
    return {"x": torch.tensor(structural_features(A_mp)),
            "P": _norm_adj(A_mp), "n": n,
            "pos": torch.tensor(np.c_[er[sup], ec[sup]], dtype=torch.long)}


def train_episodic(episodes: list, seed: int) -> SAGE:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SAGE(episodes[0]["x"].shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    lossf = nn.BCEWithLogitsLoss()
    for step in range(STEPS):
        ep = episodes[rng.integers(0, len(episodes))]
        neg = torch.tensor(
            rng.integers(0, ep["n"], size=(len(ep["pos"]), 2)),
            dtype=torch.long)
        h = model.encode(ep["x"], ep["P"])
        logits = torch.cat([model.score(h, ep["pos"]),
                            model.score(h, neg)])
        y = torch.cat([torch.ones(len(ep["pos"])),
                       torch.zeros(len(neg))])
        loss = lossf(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0:
            log(f"    step {step} loss={loss.item():.4f}")
    return model


def main():
    os.makedirs(RES, exist_ok=True)
    g_full = load_domain(OUT_ROOT, "full_cpc_v2")
    A = g_full["A"].tocsr()
    doms = {x[4:]: load_domain(OUT_ROOT, x) for x in os.listdir(OUT_ROOT)
            if x.startswith("dom_")}

    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        log(f"seed={seed}: subgraphs {N_SUB} preparing")
        episodes = []
        t0 = time.time()
        while len(episodes) < N_SUB:
            n_t = int(rng.integers(800, 3001))
            nodes = rw_subgraph(A, rng, n_t)
            ep = prep_episode(A[nodes][:, nodes], rng)
            if ep is not None:
                episodes.append(ep)
        log(f"  prepared ({time.time()-t0:.0f}s), training {STEPS} steps")
        m = train_episodic(episodes, seed)
        for lab, g in doms.items():
            r = evaluate(m, g, "test")
            rows.append({"seed": seed, "domain": lab,
                         "episodic_AUC": r["auc"], "episodic_AP": r["ap"]})
        mean = np.mean([r["episodic_AUC"] for r in rows
                        if r["seed"] == seed])
        log(f"  seed={seed} E1 mean AUC={mean:.4f}")

    raw = pd.DataFrame(rows)
    raw.to_csv(f"{RES}/e1c_episodic_raw.csv", index=False,
               encoding="utf-8-sig")
    agg = (raw.groupby("domain")
           .agg(episodic_AUC=("episodic_AUC", "mean"),
                episodic_AUC_sd=("episodic_AUC", "std"))
           .reset_index())
    tr = pd.read_csv(os.path.join(ROOT, "reference", 
                                  "transfer_raw.csv"), index_col=0)
    agg["IF_specialist_AUC"] = agg["domain"].map(
        {d: tr.loc[d, d] for d in tr.index})
    agg["vs_specialist"] = agg["episodic_AUC"] / agg["IF_specialist_AUC"]
    agg.to_csv(f"{RES}/e1c_episodic.csv", index=False, encoding="utf-8-sig")
    log(f"episodic mean AUC={agg['episodic_AUC'].mean():.4f}, "
        f"vs_specialist={agg['vs_specialist'].mean():.4f}")


if __name__ == "__main__":
    main()
