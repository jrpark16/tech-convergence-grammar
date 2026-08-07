"""Pair-level semantic features (taxonomy indicators, PPMI-SVD cosine) and the hybrid structural+semantic model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.utils.extmath import randomized_svd

from hardtask_v1 import sample_negatives, common_neighbors
from transfer_v1 import DEVICE, _norm_adj, structural_features


def node_names(g: dict) -> np.ndarray:
    """  → CPC   ."""
    inv = {v: k for k, v in g["idx"].items()}
    return np.array([inv[i] for i in range(g["n"])], dtype=object)


def cooc_vectors(A: sp.csr_matrix, dim: int = 64, seed: int = 42) -> np.ndarray:
    """PPMI +  SVD →    ( )."""
    W = A.astype(np.float64)
    total = W.sum()
    if total == 0:
        return np.zeros((A.shape[0], dim))
    row = np.asarray(W.sum(1)).ravel()
    col = np.asarray(W.sum(0)).ravel()
    C = W.tocoo()
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((C.data * total) / (row[C.row] * col[C.col]))
    pmi[~np.isfinite(pmi)] = 0.0
    ppmi = sp.coo_matrix((np.maximum(pmi, 0), (C.row, C.col)),
                         shape=W.shape).tocsr()
    k = min(dim, min(ppmi.shape) - 1)
    U, S, _ = randomized_svd(ppmi, n_components=max(k, 2), random_state=seed)
    V = U * np.sqrt(S)
    nrm = np.linalg.norm(V, axis=1, keepdims=True)
    return V / np.maximum(nrm, 1e-9)


def semantic_pair_features(g: dict, pairs: np.ndarray,
                           cache_key: str = "_sem") -> np.ndarray:
    """    [n_pairs, 4].     ."""
    if len(pairs) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    cache = g.setdefault(cache_key, {})
    if "names" not in cache:
        cache["names"] = node_names(g)
        cache["vecs"] = cooc_vectors(g["A"])
        rng = np.random.default_rng(0)
        m = min(20000, g["n"] * 5)
        s = rng.integers(0, g["n"], size=(m, 2))
        ref = (cache["vecs"][s[:, 0]] * cache["vecs"][s[:, 1]]).sum(1)
        cache["ref"] = np.sort(ref)

    nm, V, ref = cache["names"], cache["vecs"], cache["ref"]
    u, v = pairs[:, 0], pairs[:, 1]
    su, sv = nm[u], nm[v]

    def _pre(arr, k):
        return np.array([s[:k] for s in arr], dtype=object)

    same_sec = (_pre(su, 1) == _pre(sv, 1)).astype(np.float32)
    same_cls = (_pre(su, 3) == _pre(sv, 3)).astype(np.float32)
    same_sub = (_pre(su, 4) == _pre(sv, 4)).astype(np.float32)
    cos = (V[u] * V[v]).sum(1)
    cos_rank = np.searchsorted(ref, cos) / max(len(ref), 1)
    return np.c_[same_sec, same_cls, same_sub, cos_rank].astype(np.float32)


class HybridLP(nn.Module):
    """ GNN  +    →  .

    use_struct=False  GNN     (SEM ),
    use_sem=False     (STRUCT ).
    """

    def __init__(self, in_dim: int = 6, hid: int = 64, out: int = 32,
                 n_sem: int = 4, use_struct: bool = True, use_sem: bool = True):
        super().__init__()
        self.use_struct, self.use_sem = use_struct, use_sem
        if use_struct:
            self.w1s, self.w1n = nn.Linear(in_dim, hid), nn.Linear(in_dim, hid)
            self.w2s, self.w2n = nn.Linear(hid, out), nn.Linear(hid, out)
        d = (2 * out if use_struct else 0) + (n_sem if use_sem else 0)
        self.dec = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 1))

    def encode(self, x, P):
        if not self.use_struct:
            return None
        h = torch.relu(self.w1s(x) + self.w1n(torch.sparse.mm(P, x)))
        h = self.w2s(h) + self.w2n(torch.sparse.mm(P, h))
        return torch.nn.functional.normalize(h, dim=1)

    def score(self, h, pairs, sem):
        parts = []
        if self.use_struct:
            u, v = h[pairs[:, 0]], h[pairs[:, 1]]
            parts += [u * v, (u - v).abs()]
        if self.use_sem:
            parts.append(sem)
        return self.dec(torch.cat(parts, 1)).squeeze(-1)


def _mp_split(g: dict, sup_frac: float, seed: int):
    """ /   ."""
    rng = np.random.default_rng(seed)
    A = g["A"].tocoo()
    up = A.row < A.col
    er, ec = A.row[up], A.col[up]
    m = len(er)
    perm = rng.permutation(m)
    ns = max(1, int(m * sup_frac))
    si, mi = perm[:ns], perm[ns:]
    n = g["n"]
    A_mp = sp.coo_matrix((np.ones(len(mi)), (er[mi], ec[mi])), shape=(n, n))
    A_mp = ((A_mp + A_mp.T) > 0).astype(np.float32).tocsr()
    return A_mp, np.c_[er[si], ec[si]], rng


def train_condition(g: dict, condition: str, level: str = "T2",
                    epochs: int = 300, lr: float = 0.01, hid: int = 64,
                    out: int = 32, sup_frac: float = 0.15,
                    seed: int = 42) -> HybridLP:
    """condition ∈ {'STRUCT','SEM','BOTH'}  training."""
    torch.manual_seed(seed)
    use_st = condition in ("STRUCT", "BOTH")
    use_sm = condition in ("SEM", "BOTH")
    A_mp, pos, rng = _mp_split(g, sup_frac, seed)

    known = set(map(tuple, np.sort(np.array(A_mp.nonzero()).T, axis=1)))
    mode = {"T1": "random", "T2": "degmatch", "T3": "hard"}[level]
    pool = sample_negatives(A_mp, pos, mode, known, seed=seed)

    g_mp = {**g, "A": A_mp, "idx": g["idx"], "n": g["n"]}
    x = torch.tensor(structural_features(A_mp)).to(DEVICE) if use_st else None
    P = _norm_adj(A_mp) if use_st else None
    pos_t = torch.tensor(pos, dtype=torch.long).to(DEVICE)
    sem_pos = torch.tensor(semantic_pair_features(g_mp, pos)).to(DEVICE) \
        if use_sm else None

    model = HybridLP(6, hid, out, 4, use_st, use_sm).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()

    for ep in range(epochs):
        neg = pool[rng.integers(0, len(pool), len(pos))] if len(pool) \
            else rng.integers(0, g["n"], size=(len(pos), 2))
        neg_t = torch.tensor(neg, dtype=torch.long).to(DEVICE)
        sem_neg = torch.tensor(semantic_pair_features(g_mp, neg)).to(DEVICE) \
            if use_sm else None
        h = model.encode(x, P)
        logits = torch.cat([model.score(h, pos_t, sem_pos),
                            model.score(h, neg_t, sem_neg)])
        y = torch.cat([torch.ones(len(pos)), torch.zeros(len(neg))]).to(DEVICE)
        loss = lossf(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
    return model


@torch.no_grad()
def eval_condition(model: HybridLP, g: dict, task: dict) -> float:
    """training  (   )  ."""
    if task["n_pos"] == 0:
        return np.nan
    cache = g.setdefault("_cache", {})
    if model.use_struct and "x" not in cache:
        cache["x"] = torch.tensor(structural_features(g["A"])).to(DEVICE)
        cache["P"] = _norm_adj(g["A"])
    x = cache.get("x"); P = cache.get("P")
    model.eval()
    h = model.encode(x, P) if model.use_struct else None
    outs = []
    for arr in (task["pos"], task["neg"]):
        sem = torch.tensor(semantic_pair_features(g, arr)).to(DEVICE) \
            if model.use_sem else None
        outs.append(model.score(h, torch.tensor(arr, dtype=torch.long).to(DEVICE),
                                sem).cpu().numpy())
    y = np.r_[np.ones(len(task["pos"])), np.zeros(len(task["neg"]))]
    return float(roc_auc_score(y, np.r_[outs[0], outs[1]]))


def pooled_t3(graphs: dict, tasks: dict, model_fn, min_pos: int = 10) -> dict:
    """   T3    ."""
    ys, ss = [], []
    for lab, g in graphs.items():
        t = tasks.get((lab, "T3"))
        if t is None or t["n_pos"] < min_pos:
            continue
        m = model_fn(lab)
        if m is None:
            continue
        try:
            auc = eval_condition(m, g, t)
        except Exception:
            continue
        if np.isnan(auc):
            continue
        ys.append(np.r_[np.ones(len(t["pos"])), np.zeros(len(t["neg"]))])
        ss.append((auc, len(t["pos"])))
    if not ss:
        return {"pooled_auc": np.nan, "n_domains": 0, "n_pos": 0}
    w = np.array([n for _, n in ss], dtype=float)
    a = np.array([x for x, _ in ss])
    return {"pooled_auc": float((a * w).sum() / w.sum()),
            "n_domains": len(ss), "n_pos": int(w.sum())}


def train_multi_condition(graphs: list[dict], condition: str, level: str = "T2",
                          epochs: int = 400, lr: float = 0.01, hid: int = 64,
                          out: int = 32, sup_frac: float = 0.15,
                          seed: int = 42, balanced: bool = True) -> HybridLP:
    """   pretrain (LODO training).    ."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    use_st = condition in ("STRUCT", "BOTH")
    use_sm = condition in ("SEM", "BOTH")
    mode = {"T1": "random", "T2": "degmatch", "T3": "hard"}[level]

    prep = []
    for g in graphs:
        A_mp, pos, _ = _mp_split(g, sup_frac, seed)
        known = set(map(tuple, np.sort(np.array(A_mp.nonzero()).T, axis=1)))
        pool = sample_negatives(A_mp, pos, mode, known, seed=seed)
        g_mp = {**g, "A": A_mp}
        prep.append({
            "x": torch.tensor(structural_features(A_mp)).to(DEVICE) if use_st else None,
            "P": _norm_adj(A_mp) if use_st else None,
            "pos": pos, "pool": pool, "g_mp": g_mp, "n": g["n"]})

    k = min(len(p["pos"]) for p in prep) if balanced else None
    model = HybridLP(6, hid, out, 4, use_st, use_sm).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()

    for ep in range(epochs):
        opt.zero_grad()
        for p in prep:
            pos = p["pos"]
            if k is not None and len(pos) > k:
                pos = pos[rng.choice(len(pos), k, replace=False)]
            pool = p["pool"]
            neg = pool[rng.integers(0, len(pool), len(pos))] if len(pool) \
                else rng.integers(0, p["n"], size=(len(pos), 2))
            sp_ = torch.tensor(semantic_pair_features(p["g_mp"], pos)).to(DEVICE) \
                if use_sm else None
            sn_ = torch.tensor(semantic_pair_features(p["g_mp"], neg)).to(DEVICE) \
                if use_sm else None
            h = model.encode(p["x"], p["P"])
            logits = torch.cat([
                model.score(h, torch.tensor(pos, dtype=torch.long).to(DEVICE), sp_),
                model.score(h, torch.tensor(neg, dtype=torch.long).to(DEVICE), sn_)])
            y = torch.cat([torch.ones(len(pos)), torch.zeros(len(neg))]).to(DEVICE)
            (lossf(logits, y) / len(prep)).backward()
        opt.step()
    return model
