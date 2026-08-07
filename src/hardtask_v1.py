"""Negative sampling (random / degree-matched / hard) and common-neighbour utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from transfer_v1 import SAGE, DEVICE, _norm_adj, structural_features


def common_neighbors(A: sp.csr_matrix, pairs: np.ndarray) -> np.ndarray:
    """   ()."""
    if len(pairs) == 0:
        return np.zeros(0)
    return np.asarray(A[pairs[:, 0]].multiply(A[pairs[:, 1]]).sum(1)).ravel()


def _degree_bins(deg: np.ndarray, n_bins: int = 20) -> tuple:
    """     →   ."""
    ld = np.log1p(deg)
    edges = np.unique(np.quantile(ld, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.digitize(ld, edges[1:-1]), 0, len(edges) - 2)
    by_bin = {k: np.where(b == k)[0] for k in np.unique(b)}
    return b, by_bin


def sample_negatives(A: sp.csr_matrix, pos: np.ndarray, mode: str,
                     known: set, seed: int = 42,
                     max_try: int = 200) -> np.ndarray:
    """  .

    mode='random'      
    mode='degmatch'        
    mode='hard'        +  0  
    """
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    deg = np.asarray(A.sum(1)).ravel()
    out = []

    if mode == "random":
        while len(out) < len(pos):
            u, v = rng.integers(0, n, 2)
            if u == v:
                continue
            p = (min(u, v), max(u, v))
            if p not in known:
                out.append(p)
        return np.array(out)

    b, by_bin = _degree_bins(deg)
    need = len(pos)
    bu_list = [by_bin.get(b[u], np.array([u])) for u, _ in pos]
    bv_list = [by_bin.get(b[v], np.array([v])) for _, v in pos]
    got = np.full(need, -1, dtype=object)
    remaining = np.arange(need)

    for _ in range(max_try):
        if len(remaining) == 0:
            break
        cu = np.array([bu_list[i][rng.integers(len(bu_list[i]))] for i in remaining])
        cv = np.array([bv_list[i][rng.integers(len(bv_list[i]))] for i in remaining])
        cand = np.c_[np.minimum(cu, cv), np.maximum(cu, cv)]
        ok = cand[:, 0] != cand[:, 1]
        ok &= ~np.array([tuple(p) in known for p in cand])
        if mode == "hard" and ok.any():
            cn = np.zeros(len(cand))
            cn[ok] = common_neighbors(A, cand[ok])
            ok &= (cn == 0)
        for i, idx in enumerate(remaining):
            if ok[i]:
                got[idx] = tuple(cand[i])
        remaining = remaining[~ok]

    out = [p for p in got if p != -1]
    return np.array(out) if out else np.zeros((0, 2), dtype=int)


def build_task(g: dict, level: str, split: str = "test",
               seed: int = 42) -> dict:
    """   . : pos, neg, ."""
    A = g["A"]
    pos = g[f"{split}_pos"]
    if len(pos) == 0:
        return {"pos": pos, "neg": pos, "n_pos": 0}
    known = set(map(tuple, np.sort(np.array(A.nonzero()).T, axis=1)))
    known |= set(map(tuple, np.sort(pos, axis=1)))

    if level == "T3":
        cn = common_neighbors(A, pos)
        pos = pos[cn == 0]
        if len(pos) < 50:
            return {"pos": pos, "neg": np.zeros((0, 2), int), "n_pos": len(pos)}

    mode = {"T1": "random", "T2": "degmatch", "T3": "hard"}[level]
    neg = sample_negatives(A, pos, mode, known, seed=seed)
    k = min(len(pos), len(neg))
    return {"pos": pos[:k], "neg": neg[:k], "n_pos": k}


def heuristics_on(A: sp.csr_matrix, pos: np.ndarray,
                  neg: np.ndarray) -> dict:
    """CN/AA/Jaccard/PA  ·  ."""
    if len(pos) == 0 or len(neg) == 0:
        return {}
    deg = np.asarray(A.sum(1)).ravel()
    inv = 1.0 / np.log(np.maximum(deg, 2))
    P = np.vstack([pos, neg])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    Ac = A.tocsr()
    cn = common_neighbors(A, P)
    aa = np.array([inv[np.intersect1d(Ac[u].indices, Ac[v].indices)].sum()
                   for u, v in P])
    uni = np.array([len(np.union1d(Ac[u].indices, Ac[v].indices)) for u, v in P])
    ja = np.divide(cn, np.maximum(uni, 1))
    pa = deg[P[:, 0]] * deg[P[:, 1]]
    out = {}
    for name, s in [("CN", cn), ("AA", aa), ("Jaccard", ja), ("PA", pa)]:
        out[name] = roc_auc_score(y, s) if len(np.unique(s)) > 1 else 0.5
    return out


def train_leveled(g: dict, level: str, epochs: int = 300, lr: float = 0.01,
                  hid: int = 64, out: int = 32, sup_frac: float = 0.15,
                  seed: int = 42) -> SAGE:
    """      training (training– )."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    A = g["A"].tocoo()
    up = A.row < A.col
    er, ec = A.row[up], A.col[up]
    m = len(er)
    perm = rng.permutation(m)
    n_sup = max(1, int(m * sup_frac))
    si, mi = perm[:n_sup], perm[n_sup:]
    n = g["n"]
    A_mp = sp.coo_matrix((np.ones(len(mi)), (er[mi], ec[mi])), shape=(n, n))
    A_mp = ((A_mp + A_mp.T) > 0).astype(np.float32).tocsr()

    pos = np.c_[er[si], ec[si]]
    if level == "T3":
        cn = common_neighbors(A_mp, pos)
        pos = pos[cn == 0]
        if len(pos) < 50:
            pos = np.c_[er[si], ec[si]]
    known = set(map(tuple, np.sort(np.array(A_mp.nonzero()).T, axis=1)))
    mode = {"T1": "random", "T2": "degmatch", "T3": "hard"}[level]

    x = torch.tensor(structural_features(A_mp)).to(DEVICE)
    P = _norm_adj(A_mp)
    pos_t = torch.tensor(pos, dtype=torch.long).to(DEVICE)
    model = SAGE(x.shape[1], hid, out).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()

    pool = sample_negatives(A_mp, pos, mode, known, seed=seed) \
        if mode != "random" else None

    for ep in range(epochs):
        if pool is not None and len(pool):
            neg = pool[rng.integers(0, len(pool), len(pos))]
        else:
            neg = rng.integers(0, n, size=(len(pos), 2))
        neg_t = torch.tensor(neg, dtype=torch.long).to(DEVICE)
        h = model.encode(x, P)
        logits = torch.cat([model.score(h, pos_t), model.score(h, neg_t)])
        y = torch.cat([torch.ones(len(pos)), torch.zeros(len(neg))]).to(DEVICE)
        loss = lossf(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
    return model


@torch.no_grad()
def eval_on_task(model: SAGE, g: dict, task: dict) -> float:
    """ (pos/neg)  AUC."""
    if task["n_pos"] == 0:
        return np.nan
    cache = g.setdefault("_cache", {})
    if "x" not in cache:
        cache["x"] = torch.tensor(structural_features(g["A"])).to(DEVICE)
        cache["P"] = _norm_adj(g["A"])
    model.eval()
    h = model.encode(cache["x"], cache["P"])
    s = torch.cat([
        model.score(h, torch.tensor(task["pos"], dtype=torch.long).to(DEVICE)),
        model.score(h, torch.tensor(task["neg"], dtype=torch.long).to(DEVICE))
    ]).cpu().numpy()
    y = np.r_[np.ones(len(task["pos"])), np.zeros(len(task["neg"]))]
    return float(roc_auc_score(y, s))


def path_distance_sample(A: sp.csr_matrix, pairs: np.ndarray,
                         k: int = 300, seed: int = 42) -> pd.Series:
    """      ()."""
    import networkx as nx
    if len(pairs) == 0:
        return pd.Series(dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pairs), min(k, len(pairs)), replace=False)
    G = nx.from_scipy_sparse_array(A)
    d = []
    for u, v in pairs[idx]:
        try:
            d.append(nx.shortest_path_length(G, int(u), int(v)))
        except nx.NetworkXNoPath:
            d.append(np.inf)
    return pd.Series(d).value_counts().sort_index()
