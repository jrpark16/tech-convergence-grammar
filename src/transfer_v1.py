"""Identity-free structural features, GraphSAGE link predictor, rollback split v2, heuristic baselines and evaluation."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- split

def rollback_split_v2(edges: pd.DataFrame, label: str, out_root: str,
                      cut: int = 2012, val_until: int = 2015,
                      test_until: int = 2018, min_support: int = 3,
                      seed: int = 42) -> dict:
    """A split +  .

      = (1) training  , (2)   >= min_support,
    (3) **   training  ** ( CPC   ,
    transductive GNN    ).
    """
    rng = np.random.default_rng(seed)
    d = os.path.join(out_root, label)
    os.makedirs(d, exist_ok=True)

    train = (edges[edges["year"] <= cut]
             .groupby(["src", "dst"], as_index=False)["weight"].sum())
    train_pairs = set(zip(train["src"], train["dst"]))
    train_nodes = set(train["src"]) | set(train["dst"])

    def _future(y0, y1):
        fut = (edges[(edges["year"] >= y0) & (edges["year"] <= y1)]
               .groupby(["src", "dst"], as_index=False)["weight"].sum())
        fut = fut[fut["weight"] >= min_support]
        if fut.empty:
            return pd.DataFrame(columns=["src", "dst", "weight"]), 0
        pairs = pd.Series(list(zip(fut["src"], fut["dst"])), index=fut.index)
        fut = fut[~pairs.isin(train_pairs)]
        n_before = len(fut)
        fut = fut[fut["src"].isin(train_nodes) & fut["dst"].isin(train_nodes)]
        return fut, n_before - len(fut)

    val_pos, drop_v = _future(cut + 1, val_until)
    test_pos, drop_t = _future(val_until + 1, test_until)

    nodes = sorted(train_nodes)
    known = train_pairs | set(zip(val_pos["src"], val_pos["dst"])) \
        | set(zip(test_pos["src"], test_pos["dst"]))

    def _neg(k):
        out, guard = set(), 0
        while len(out) < k and guard < k * 60:
            a, b = rng.choice(nodes, 2, replace=False)
            p = (a, b) if a < b else (b, a)
            if p not in known:
                out.add(p)
            guard += 1
        return pd.DataFrame(sorted(out), columns=["src", "dst"])

    val_neg, test_neg = _neg(len(val_pos)), _neg(len(test_pos))

    for name, df in [("train_edges", train), ("split_val_pos", val_pos),
                     ("split_val_neg", val_neg), ("split_test_pos", test_pos),
                     ("split_test_neg", test_neg)]:
        df.to_csv(f"{d}/{name}.csv", index=False, encoding="utf-8-sig")

    leak = (set(zip(val_pos["src"], val_pos["dst"])) |
            set(zip(test_pos["src"], test_pos["dst"]))) & train_pairs
    assert not leak, f"{label}: split leakage {len(leak)}"

    return {"label": label, "train_edges": len(train), "train_nodes": len(nodes),
            "val_pos": len(val_pos), "test_pos": len(test_pos),
            "_excluded_val": drop_v, "_excluded_test": drop_t}


def load_domain(out_root: str, label: str) -> dict:
    """split  · ."""
    d = os.path.join(out_root, label)
    tr = pd.read_csv(f"{d}/train_edges.csv")
    nodes = sorted(set(tr["src"]) | set(tr["dst"]))
    idx = {n: i for i, n in enumerate(nodes)}
    r = tr["src"].map(idx).values
    c = tr["dst"].map(idx).values
    n = len(nodes)
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float32)

    def _pairs(name):
        p = pd.read_csv(f"{d}/{name}.csv")
        if p.empty:
            return np.zeros((0, 2), dtype=int)
        m = p["src"].isin(idx) & p["dst"].isin(idx)
        p = p[m]
        return np.c_[p["src"].map(idx).values, p["dst"].map(idx).values]

    return {"label": label, "A": A, "n": n, "idx": idx, "_cache": {},
            "val_pos": _pairs("split_val_pos"), "val_neg": _pairs("split_val_neg"),
            "test_pos": _pairs("split_test_pos"), "test_neg": _pairs("split_test_neg")}


def _triangles_chunked(A: sp.csr_matrix, chunk: int = 500) -> np.ndarray:
    """      (A@A    —  )."""
    n = A.shape[0]
    tri = np.zeros(n)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        blk = (A[s:e] @ A).multiply(A[s:e])
        tri[s:e] = np.asarray(blk.sum(1)).ravel() / 2.0
    return tri


def structural_features(A: sp.csr_matrix) -> np.ndarray:
    """  6 →     [0,1].

      :  ·    
       . (    )
    """
    import networkx as nx

    n = A.shape[0]
    deg = np.asarray(A.sum(1)).ravel()
    safe = np.maximum(deg, 1)

    tri = _triangles_chunked(A)
    denom = np.maximum(safe * (safe - 1), 1.0)
    clust = np.where(deg > 1, 2 * tri / denom, 0.0)
    avg_nb = np.asarray(A @ deg).ravel() / safe

    P = sp.diags(1.0 / safe) @ A
    pr = np.full(n, 1.0 / n)
    for _ in range(50):
        nxt = 0.15 / n + 0.85 * (P.T @ pr)
        if np.abs(nxt - pr).sum() < 1e-9:
            pr = nxt
            break
        pr = nxt

    G = nx.from_scipy_sparse_array(A)
    G.remove_edges_from(nx.selfloop_edges(G))
    core = np.zeros(n)
    for k, v in nx.core_number(G).items():
        core[k] = v

    feats = np.c_[np.log1p(deg), clust, avg_nb, pr, core, np.log1p(tri)]
    ranks = np.apply_along_axis(
        lambda v: pd.Series(v).rank(pct=True).values, 0, feats)
    return ranks.astype(np.float32)


def _norm_adj(A: sp.csr_matrix) -> torch.Tensor:
    """ summary    → torch sparse."""
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    P = sp.diags(1.0 / deg) @ A
    P = P.tocoo()
    i = torch.tensor(np.vstack([P.row, P.col]), dtype=torch.long)
    v = torch.tensor(P.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(i, v, P.shape).coalesce().to(DEVICE)


class SAGE(nn.Module):
    """GraphSAGE( summary)  +  ."""

    def __init__(self, in_dim: int = 6, hid: int = 64, out: int = 32):
        super().__init__()
        self.w1s, self.w1n = nn.Linear(in_dim, hid), nn.Linear(in_dim, hid)
        self.w2s, self.w2n = nn.Linear(hid, out), nn.Linear(hid, out)
        self.dec = nn.Sequential(nn.Linear(2 * out, 32), nn.ReLU(),
                                 nn.Linear(32, 1))

    def encode(self, x, P):
        h = torch.relu(self.w1s(x) + self.w1n(torch.sparse.mm(P, x)))
        h = self.w2s(h) + self.w2n(torch.sparse.mm(P, h))
        return torch.nn.functional.normalize(h, dim=1)

    def score(self, h, pairs):
        u, v = h[pairs[:, 0]], h[pairs[:, 1]]
        return self.dec(torch.cat([u * v, (u - v).abs()], 1)).squeeze(-1)


def train_domain(g: dict, epochs: int = 300, lr: float = 0.01,
                 hid: int = 64, out: int = 32, sup_frac: float = 0.15,
                 seed: int = 42, verbose: bool = False) -> SAGE:
    """   pretrain.

    training  (85%) (15%)   .
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    A = g["A"].tocoo()
    upper = A.row < A.col
    er, ec = A.row[upper], A.col[upper]
    m = len(er)
    perm = rng.permutation(m)
    n_sup = max(1, int(m * sup_frac))
    sup_idx, mp_idx = perm[:n_sup], perm[n_sup:]

    n = g["n"]
    A_mp = sp.coo_matrix((np.ones(len(mp_idx)), (er[mp_idx], ec[mp_idx])),
                         shape=(n, n))
    A_mp = ((A_mp + A_mp.T) > 0).astype(np.float32).tocsr()

    x = torch.tensor(structural_features(A_mp)).to(DEVICE)
    P = _norm_adj(A_mp)
    pos = torch.tensor(np.c_[er[sup_idx], ec[sup_idx]], dtype=torch.long).to(DEVICE)

    model = SAGE(x.shape[1], hid, out).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()

    for ep in range(epochs):
        model.train()
        neg = torch.tensor(rng.integers(0, n, size=(len(sup_idx), 2)),
                           dtype=torch.long).to(DEVICE)
        h = model.encode(x, P)
        logits = torch.cat([model.score(h, pos), model.score(h, neg)])
        y = torch.cat([torch.ones(len(pos)), torch.zeros(len(neg))]).to(DEVICE)
        loss = lossf(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if verbose and ep % 100 == 0:
            print(f"    ep{ep} loss={loss.item():.4f}")
    return model


@torch.no_grad()
def evaluate(model: SAGE, g: dict, split: str = "test") -> dict:
    """  g   (   )."""
    pos, neg = g[f"{split}_pos"], g[f"{split}_neg"]
    if len(pos) == 0 or len(neg) == 0:
        return {"auc": np.nan, "ap": np.nan, "n_pos": len(pos)}
    cache = g.setdefault("_cache", {})
    if "x" not in cache:
        cache["x"] = torch.tensor(structural_features(g["A"])).to(DEVICE)
        cache["P"] = _norm_adj(g["A"])
    x, P = cache["x"], cache["P"]
    model.eval()
    h = model.encode(x, P)
    s = torch.cat([
        model.score(h, torch.tensor(pos, dtype=torch.long).to(DEVICE)),
        model.score(h, torch.tensor(neg, dtype=torch.long).to(DEVICE))]).cpu().numpy()
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return {"auc": roc_auc_score(y, s), "ap": average_precision_score(y, s),
            "n_pos": len(pos)}


def heuristic_baselines(g: dict, split: str = "test") -> dict:
    """  4 (GNN    )."""
    pos, neg = g[f"{split}_pos"], g[f"{split}_neg"]
    if len(pos) == 0:
        return {}
    A = g["A"]
    deg = np.asarray(A.sum(1)).ravel()
    inv = 1.0 / np.log(np.maximum(deg, 2))
    pairs = np.vstack([pos, neg])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    Ac = A.tocsr()
    out = {}
    cn, aa, ja, pa = [], [], [], []
    for u, v in pairs:
        nu, nv = Ac[u].indices, Ac[v].indices
        common = np.intersect1d(nu, nv, assume_unique=False)
        cn.append(len(common))
        aa.append(inv[common].sum() if len(common) else 0.0)
        uni = len(np.union1d(nu, nv))
        ja.append(len(common) / uni if uni else 0.0)
        pa.append(deg[u] * deg[v])
    for name, s in [("CN", cn), ("AA", aa), ("Jaccard", ja), ("PA", pa)]:
        out[name] = roc_auc_score(y, np.array(s, dtype=float))
    return out


def null_rewire(g: dict, seed: int = 42, n_swap_mult: int = 10) -> dict:
    """  (  ) training  ."""
    rng = np.random.default_rng(seed)
    A = g["A"].tocoo()
    upper = A.row < A.col
    e = np.c_[A.row[upper], A.col[upper]]
    eset = set(map(tuple, e))
    m = len(e)
    for _ in range(n_swap_mult * m):
        i, j = rng.integers(0, m, 2)
        if i == j:
            continue
        a, b = e[i]; c, d = e[j]
        if len({a, b, c, d}) < 4:
            continue
        n1 = (min(a, d), max(a, d)); n2 = (min(c, b), max(c, b))
        if n1 in eset or n2 in eset:
            continue
        eset.discard((a, b)); eset.discard((c, d))
        eset.add(n1); eset.add(n2)
        e[i] = n1; e[j] = n2
    n = g["n"]
    A2 = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A2 = ((A2 + A2.T) > 0).astype(np.float32).tocsr()
    return {**g, "A": A2, "label": g["label"] + "_null"}


def regime_distance(ind: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """  ()    ."""
    cols = ["science_linkage", "cycle_time", "self_citation_rate",
            "applicant_hhi", "convergence_entropy", "codes_per_patent"]
    sub = ind[ind["label"].isin(labels)].set_index("label").loc[labels, cols]
    Z = StandardScaler().fit_transform(sub.values)
    D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    return pd.DataFrame(D, index=labels, columns=labels)


def mantel_test(M1: np.ndarray, M2: np.ndarray, n_perm: int = 9999,
                seed: int = 42) -> tuple[float, float]:
    """   (/  ). : (r, p)."""
    rng = np.random.default_rng(seed)
    n = M1.shape[0]
    iu = np.triu_indices(n, 1)
    v1, v2 = M1[iu], M2[iu]
    ok = ~(np.isnan(v1) | np.isnan(v2))
    r_obs = np.corrcoef(v1[ok], v2[ok])[0, 1]
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(n)
        vp = M2[p][:, p][iu]
        m = ~(np.isnan(v1) | np.isnan(vp))
        if abs(np.corrcoef(v1[m], vp[m])[0, 1]) >= abs(r_obs):
            cnt += 1
    return float(r_obs), (cnt + 1) / (n_perm + 1)


def train_multi(graphs: list[dict], epochs: int = 400, lr: float = 0.01,
                hid: int = 64, out: int = 32, sup_frac: float = 0.15,
                seed: int = 42, balanced: bool = True) -> SAGE:
    """    pretrain (leave-one-domain-out training).

    balanced=True        
    (  2~3   ).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    prepared = []
    for g in graphs:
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
        prepared.append({
            "x": torch.tensor(structural_features(A_mp)).to(DEVICE),
            "P": _norm_adj(A_mp), "n": n,
            "pos": np.c_[er[si], ec[si]]})

    k = min(len(p["pos"]) for p in prepared) if balanced else None
    model = SAGE(6, hid, out).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()

    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        total = 0.0
        for p in prepared:
            pos = p["pos"]
            if k is not None and len(pos) > k:
                pos = pos[rng.choice(len(pos), k, replace=False)]
            pos_t = torch.tensor(pos, dtype=torch.long).to(DEVICE)
            neg_t = torch.tensor(rng.integers(0, p["n"], size=(len(pos), 2)),
                                 dtype=torch.long).to(DEVICE)
            h = model.encode(p["x"], p["P"])
            logits = torch.cat([model.score(h, pos_t), model.score(h, neg_t)])
            y = torch.cat([torch.ones(len(pos)), torch.zeros(len(pos))]).to(DEVICE)
            loss = lossf(logits, y) / len(prepared)
            loss.backward()
            total += loss.item()
        opt.step()
    return model


def leave_one_domain_out(graphs: dict, epochs: int = 400,
                         seed: int = 42) -> pd.DataFrame:
    """     pretrain →   zero-shot .

      GFM ('  ')  .
    : zero-shot() vs training() vs  ().
    """
    labels = list(graphs)
    rows = []
    for held in labels:
        others = [graphs[l] for l in labels if l != held]
        m = train_multi(others, epochs=epochs, seed=seed)
        zs = evaluate(m, graphs[held])
        own = evaluate(train_domain(graphs[held], epochs=epochs, seed=seed),
                       graphs[held])
        hb = heuristic_baselines(graphs[held])
        best_h = max(hb.values()) if hb else np.nan
        rows.append({"held_out": held, "zero_shot_AUC": zs["auc"],
                     "self_trained_AUC": own["auc"], "best_heuristic_AUC": best_h,
                     "": zs["auc"] / own["auc"] if own["auc"] else np.nan,
                     "n_test_pos": zs["n_pos"]})
        print(f"  {held}: zero-shot {zs['auc']:.3f} / training {own['auc']:.3f} "
              f"/  {best_h:.3f}")
    return pd.DataFrame(rows)
