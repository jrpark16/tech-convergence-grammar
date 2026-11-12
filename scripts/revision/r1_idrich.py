"""
Identity-rich specialists on the revision's test pairs, five seeds.

The identity-rich specialist is the main recipe with a freely learnable
embedding for every node concatenated to the structural node features, so
that the model can memorise which technology each class is. It is trained
in-domain with degree-matched negatives. For each seed, budgets of 300 and
600 epochs are trained and the checkpoint with the higher validation AUC is
kept.

  IDRICH      32-dimensional embedding, no weight decay
  IDRICH_REG  8-dimensional embedding, weight decay 1e-4

Scores are written on the same test pairs as every other model of the
leave-one-domain-out suite (output/scores_r1/lodo/<D>_<model>_s<seed>.npz)
so that r1_lodo_analysis.py includes them. The run is resumable.
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn as nn

from r1_common import DOMAINS, GRAPHS, SCORES, SEEDS, log               # adds src to sys.path
from transfer_v1 import load_domain, structural_features, _norm_adj, DEVICE
from semantic_v1 import _mp_split, semantic_pair_features
from hardtask_v1 import sample_negatives
from r1_lodo import degmatch_negs, auc, append_row

SDIR = os.path.join(SCORES, "lodo")
BUDGETS = (300, 600)
VARIANTS = {"IDRICH": {"id_dim": 32, "wd": 0.0}, "IDRICH_REG": {"id_dim": 8, "wd": 1e-4}}


class IDRichLP(nn.Module):
    """Structural features + learnable node-identity embedding + four pair features."""

    def __init__(self, n_nodes: int, id_dim: int, in_dim: int = 6, hid: int = 64, out: int = 32, n_sem: int = 4):
        super().__init__()
        self.emb = nn.Embedding(n_nodes, id_dim)
        nn.init.normal_(self.emb.weight, std=0.1)
        d_in = in_dim + id_dim
        self.w1s, self.w1n = nn.Linear(d_in, hid), nn.Linear(d_in, hid)
        self.w2s, self.w2n = nn.Linear(hid, out), nn.Linear(hid, out)
        self.dec = nn.Sequential(nn.Linear(2 * out + n_sem, 32), nn.ReLU(), nn.Linear(32, 1))

    def encode(self, x, P):
        xx = torch.cat([x, self.emb.weight], dim=1)
        h = torch.relu(self.w1s(xx) + self.w1n(torch.sparse.mm(P, xx)))
        h = self.w2s(h) + self.w2n(torch.sparse.mm(P, h))
        return torch.nn.functional.normalize(h, dim=1)

    def score(self, h, pairs, sem):
        u, v = h[pairs[:, 0]], h[pairs[:, 1]]
        return self.dec(torch.cat([u * v, (u - v).abs(), sem], 1)).squeeze(-1)


def train_idrich(g: dict, epochs: int, seed: int, id_dim: int, wd: float) -> IDRichLP:
    torch.manual_seed(seed)
    A_mp, pos, rng = _mp_split(g, 0.15, seed)
    known = set(map(tuple, np.sort(np.array(A_mp.nonzero()).T, axis=1)))
    pool = sample_negatives(A_mp, pos, "degmatch", known, seed=seed)
    g_mp = {**g, "A": A_mp}
    x = torch.tensor(structural_features(A_mp)).to(DEVICE)
    P = _norm_adj(A_mp)
    pos_t = torch.tensor(pos, dtype=torch.long).to(DEVICE)
    sem_pos = torch.tensor(semantic_pair_features(g_mp, pos)).to(DEVICE)
    model = IDRichLP(g["n"], id_dim).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=wd)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        neg = pool[rng.integers(0, len(pool), len(pos))] if len(pool) \
            else rng.integers(0, g["n"], size=(len(pos), 2))
        neg_t = torch.tensor(neg, dtype=torch.long).to(DEVICE)
        sem_neg = torch.tensor(semantic_pair_features(g_mp, neg)).to(DEVICE)
        h = model.encode(x, P)
        logits = torch.cat([model.score(h, pos_t, sem_pos), model.score(h, neg_t, sem_neg)])
        y = torch.cat([torch.ones(len(pos)), torch.zeros(len(neg))]).to(DEVICE)
        loss = lossf(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
    return model


@torch.no_grad()
def score(model: IDRichLP, g: dict, arr: np.ndarray) -> np.ndarray:
    cache = g.setdefault("_cache", {})
    if "x" not in cache:
        cache["x"] = torch.tensor(structural_features(g["A"])).to(DEVICE)
        cache["P"] = _norm_adj(g["A"])
    model.eval()
    h = model.encode(cache["x"], cache["P"])
    sem = torch.tensor(semantic_pair_features(g, arr)).to(DEVICE)
    return model.score(h, torch.tensor(arr, dtype=torch.long).to(DEVICE), sem).cpu().numpy().astype(np.float32)


def main():
    labs = list(DOMAINS)
    doms = {lab: load_domain(GRAPHS, f"dom_{lab}") for lab in labs}
    tasks = {lab: {"pos": g["test_pos"], "neg_rand": g["test_neg"], "neg_deg": degmatch_negs(g)}
             for lab, g in doms.items()}
    for seed in SEEDS:
        t0 = time.time()
        for lab in labs:
            g, t = doms[lab], tasks[lab]
            for name, cfg in VARIANTS.items():
                p = os.path.join(SDIR, f"{lab}_{name}_s{seed}.npz")
                if os.path.exists(p):
                    continue
                best = None
                for epochs in BUDGETS:
                    m = train_idrich(g, epochs, seed, cfg["id_dim"], cfg["wd"])
                    v = auc(score(m, g, g["val_pos"]), score(m, g, g["val_neg"]))
                    if best is None or v > best[1]:
                        best = (m, v, epochs)
                s = {k: score(best[0], g, t[k]) for k in ("pos", "neg_rand", "neg_deg")}
                np.savez(p, **s)
                for reg in ("rand", "deg"):
                    append_row({"seed": seed, "domain": lab, "model": name, "regime": reg,
                                "auc": auc(s["pos"], s[f"neg_{reg}"])})
            log(f"  seed={seed} {lab} done ({time.time() - t0:.0f}s)")
    log("all done")


if __name__ == "__main__":
    main()
