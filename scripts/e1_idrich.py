"""Identity-rich specialist control: node-identity embeddings added to the specialist architecture."""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

from transfer_v1 import (  # noqa: E402
    load_domain, structural_features, _norm_adj)
from semantic_v1 import (  # noqa: E402
    _mp_split, semantic_pair_features)
from hardtask_v1 import sample_negatives  # noqa: E402
from e1_round3 import degmatch_negs  # noqa: E402

OUT_ROOT = os.path.join(ROOT, "output", "graphs")
RES = os.path.join(ROOT, "output", "results")
SEEDS = [42, 43, 44]
TAG = __import__("os").environ.get("TAG", "")
BUDGETS = (300, 600)
ID_DIM = int(__import__("os").environ.get("ID_DIM", 32))


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class IDRichLP(nn.Module):
    """  +    +   ."""

    def __init__(self, n_nodes: int, in_dim: int = 6, hid: int = 64,
                 out: int = 32, n_sem: int = 4):
        super().__init__()
        self.emb = nn.Embedding(n_nodes, ID_DIM)
        nn.init.normal_(self.emb.weight, std=0.1)
        d_in = in_dim + ID_DIM
        self.w1s, self.w1n = nn.Linear(d_in, hid), nn.Linear(d_in, hid)
        self.w2s, self.w2n = nn.Linear(hid, out), nn.Linear(hid, out)
        self.dec = nn.Sequential(nn.Linear(2 * out + n_sem, 32),
                                 nn.ReLU(), nn.Linear(32, 1))

    def encode(self, x, P):
        xx = torch.cat([x, self.emb.weight], dim=1)
        h = torch.relu(self.w1s(xx) + self.w1n(torch.sparse.mm(P, xx)))
        h = self.w2s(h) + self.w2n(torch.sparse.mm(P, h))
        return torch.nn.functional.normalize(h, dim=1)

    def score(self, h, pairs, sem):
        u, v = h[pairs[:, 0]], h[pairs[:, 1]]
        return self.dec(torch.cat([u * v, (u - v).abs(), sem],
                                  1)).squeeze(-1)


def train_idrich(g: dict, epochs: int, seed: int) -> IDRichLP:
    torch.manual_seed(seed)
    A_mp, pos, rng = _mp_split(g, 0.15, seed)
    known = set(map(tuple, np.sort(np.array(A_mp.nonzero()).T, axis=1)))
    pool = sample_negatives(A_mp, pos, "degmatch", known, seed=seed)
    g_mp = {**g, "A": A_mp}
    x = torch.tensor(structural_features(A_mp))
    P = _norm_adj(A_mp)
    pos_t = torch.tensor(pos, dtype=torch.long)
    sem_pos = torch.tensor(semantic_pair_features(g_mp, pos))

    model = IDRichLP(g["n"])
    wd = float(__import__("os").environ.get("WD", 0))
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=wd)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        neg = pool[rng.integers(0, len(pool), len(pos))] if len(pool) \
            else rng.integers(0, g["n"], size=(len(pos), 2))
        neg_t = torch.tensor(neg, dtype=torch.long)
        sem_neg = torch.tensor(semantic_pair_features(g_mp, neg))
        h = model.encode(x, P)
        logits = torch.cat([model.score(h, pos_t, sem_pos),
                            model.score(h, neg_t, sem_neg)])
        y = torch.cat([torch.ones(len(pos)), torch.zeros(len(neg))])
        loss = lossf(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
    return model


@torch.no_grad()
def eval_idrich(model: IDRichLP, g: dict, pos, neg) -> float:
    from sklearn.metrics import roc_auc_score
    cache = g.setdefault("_cache_idr", {})
    if "x" not in cache:
        cache["x"] = torch.tensor(structural_features(g["A"]))
        cache["P"] = _norm_adj(g["A"])
    model.eval()
    h = model.encode(cache["x"], cache["P"])
    outs = []
    for arr in (pos, neg):
        sem = torch.tensor(semantic_pair_features(g, arr))
        outs.append(model.score(
            h, torch.tensor(arr, dtype=torch.long), sem).numpy())
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[outs[0], outs[1]]))


def main():
    os.makedirs(RES, exist_ok=True)
    doms = {x[4:]: load_domain(OUT_ROOT, x)
            for x in sorted(os.listdir(OUT_ROOT)) if x.startswith("dom_")}
    rows = []
    for lab, g in doms.items():
        neg_deg = degmatch_negs(g)
        for seed in SEEDS:
            best = None
            for epochs in BUDGETS:
                t0 = time.time()
                m = train_idrich(g, epochs, seed)
                val_auc = eval_idrich(m, g, g["val_pos"], g["val_neg"])
                if best is None or val_auc > best[1]:
                    best = (m, val_auc, epochs)
                log(f"  {lab} seed={seed} ep={epochs}: "
                    f"val={val_auc:.4f} ({time.time()-t0:.0f}s)")
            m, _, ep_used = best
            rows.append({
                "domain": lab, "seed": seed, "epochs_used": ep_used,
                "idrich_rand_AUC": eval_idrich(m, g, g["test_pos"],
                                               g["test_neg"]),
                "idrich_deg_AUC": eval_idrich(m, g, g["test_pos"],
                                              neg_deg)})
            log(f"  {lab} seed={seed}: rand={rows[-1]['idrich_rand_AUC']:.4f}"
                f" deg={rows[-1]['idrich_deg_AUC']:.4f} (ep {ep_used})")
        pd.DataFrame(rows).to_csv(f"{RES}/e1r4_idrich_raw{TAG}.csv",
                                  index=False, encoding="utf-8-sig")

    raw = pd.DataFrame(rows)
    agg = (raw.groupby("domain")
           .agg(idrich_rand=("idrich_rand_AUC", "mean"),
                idrich_rand_sd=("idrich_rand_AUC", "std"),
                idrich_deg=("idrich_deg_AUC", "mean"),
                idrich_deg_sd=("idrich_deg_AUC", "std"))
           .reset_index())
    e1 = pd.read_csv(f"{RES}/e1r3_summary.csv")
    for reg, col in [("rand", "idrich_rand"), ("deg", "idrich_deg")]:
        s = e1[e1["regime"] == reg][["domain", "SPEC_mean", "LODO_mean"]]
        s = s.rename(columns={"SPEC_mean": f"idfree_spec_{reg}",
                              "LODO_mean": f"zeroshot_{reg}"})
        agg = agg.merge(s, on="domain")
    agg["gap_rand"] = agg["idrich_rand"] - agg["idfree_spec_rand"]
    agg["gap_deg"] = agg["idrich_deg"] - agg["idfree_spec_deg"]
    agg.to_csv(f"{RES}/e1r4_idrich{TAG}.csv", index=False, encoding="utf-8-sig")
    log("=== summary ===")
    log(f"identity-rich rand={agg['idrich_rand'].mean():.4f} "
        f"vs identity-free spec {agg['idfree_spec_rand'].mean():.4f} "
        f"(gap {agg['gap_rand'].mean():+.4f})")
    log(f"identity-rich deg ={agg['idrich_deg'].mean():.4f} "
        f"vs identity-free spec {agg['idfree_spec_deg'].mean():.4f} "
        f"(gap {agg['gap_deg'].mean():+.4f})")


if __name__ == "__main__":
    main()
