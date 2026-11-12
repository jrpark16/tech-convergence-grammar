"""
Augmented recipe: the main recipe with classical proximity indices added to
its pair features.

The index-based benchmark (r1_gbm.py) is more accurate in-domain than the
main recipe. The two differ in their inputs: the index learner sees five
pair-level proximity indices that the graph model does not receive
directly. This script adds exactly those five indices (common neighbours,
Adamic-Adar, resource allocation, Jaccard, preferential attachment) to the
four pair features of the main recipe, each expressed as its rank among the
index values of the linked pairs of the same network, so that the model
stays identity-free and applicable to any network. Architecture, training
budget, negatives and seeds are those of the main recipe; no
hyperparameter is tuned and this is the only variant specified.

  SPEC_AUG      augmented recipe trained in-domain
  LODO_PP2_AUG  augmented recipe pre-trained on the ten other networks under
                the patent- and pair-level purge

Scores go to output/scores_r1/lodo/<D>_<model>_s<seed>.npz. Resumable.
Usage: python r1_aug.py [domain_label_substring]   (optional filter for a timing run)
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch

from r1_common import DOMAINS, GRAPHS, SCORES, SEEDS, log, load_train_only, named_pairs  # adds src to sys.path
import semantic_v1
from transfer_v1 import load_domain, structural_features, _norm_adj, DEVICE
from semantic_v1 import HybridLP, semantic_pair_features as _sem4
from r1_lodo import degmatch_negs, auc, EPOCHS, EPOCHS_MULTI
from r1_gbm import index_features

SDIR = os.path.join(SCORES, "lodo")
N_REF = 20000
_REF: dict = {}


def _entry(A) -> dict:
    """Reference distribution (index values of linked pairs) and a pair cache for one adjacency."""
    key = (id(A), A.shape[0], A.nnz)
    if key not in _REF:
        up = sp.triu(A, k=1).tocoo()
        rng = np.random.default_rng(0)
        k = min(N_REF, len(up.row))
        sel = rng.choice(len(up.row), k, replace=False)
        ref = np.sort(index_features(A, np.c_[up.row[sel], up.col[sel]]), axis=0)
        _REF[key] = {"ref": ref, "keys": np.empty(0, np.int64), "vals": np.empty((0, 5), np.float32)}
    return _REF[key]


def index_rank_features(g: dict, pairs: np.ndarray) -> np.ndarray:
    """Five indices of `pairs`, rank-normalised against the linked pairs of g's own network (cached)."""
    A = g["A"]
    c = _entry(A)
    n = A.shape[0]
    u = np.minimum(pairs[:, 0], pairs[:, 1]).astype(np.int64)
    v = np.maximum(pairs[:, 0], pairs[:, 1]).astype(np.int64)
    k = u * n + v
    pos = np.searchsorted(c["keys"], k)
    ok = pos < len(c["keys"])
    ok[ok] = c["keys"][pos[ok]] == k[ok]
    if not ok.all():
        mk, first = np.unique(k[~ok], return_index=True)
        mp = np.c_[u[~ok][first], v[~ok][first]]
        X = index_features(A, mp)
        R = np.empty_like(X)
        for j in range(X.shape[1]):
            lo = np.searchsorted(c["ref"][:, j], X[:, j], side="left")
            hi = np.searchsorted(c["ref"][:, j], X[:, j], side="right")
            R[:, j] = (lo + hi) / (2.0 * len(c["ref"]))
        keys = np.r_[c["keys"], mk]; vals = np.vstack([c["vals"], R.astype(np.float32)])
        order = np.argsort(keys)
        c["keys"], c["vals"] = keys[order], vals[order]
        pos = np.searchsorted(c["keys"], k)
    return c["vals"][pos]


def semantic_pair_features_aug(g: dict, pairs: np.ndarray, cache_key: str = "_sem") -> np.ndarray:
    base = _sem4(g, pairs, cache_key)
    if len(pairs) == 0:
        return np.zeros((0, 9), dtype=np.float32)
    return np.c_[base, index_rank_features(g, np.asarray(pairs))].astype(np.float32)


class HybridLP9(HybridLP):
    def __init__(self, in_dim=6, hid=64, out=32, n_sem=4, use_struct=True, use_sem=True):
        super().__init__(in_dim, hid, out, 9, use_struct, use_sem)


# route the model code through the nine-feature versions
semantic_v1.semantic_pair_features = semantic_pair_features_aug
semantic_v1.HybridLP = HybridLP9
from semantic_v1 import train_condition, train_multi_condition  # noqa: E402  (after patch)


@torch.no_grad()
def score_pairs(model, g: dict, arr: np.ndarray) -> np.ndarray:
    cache = g.setdefault("_cache", {})
    if "x" not in cache:
        cache["x"] = torch.tensor(structural_features(g["A"])).to(DEVICE)
        cache["P"] = _norm_adj(g["A"])
    model.eval()
    h = model.encode(cache["x"], cache["P"])
    sem = torch.tensor(semantic_pair_features_aug(g, arr)).to(DEVICE)
    return model.score(h, torch.tensor(arr, dtype=torch.long).to(DEVICE), sem).cpu().numpy().astype(np.float32)


def main():
    flt = sys.argv[1] if len(sys.argv) > 1 else None
    seeds = [SEEDS[0]] if flt else SEEDS
    labs = list(DOMAINS)
    doms = {lab: load_domain(GRAPHS, f"dom_{lab}") for lab in labs}
    tasks = {lab: {"pos": g["test_pos"], "neg_rand": g["test_neg"], "neg_deg": degmatch_negs(g)}
             for lab, g in doms.items()}
    purge_pairs = {lab: named_pairs(os.path.join(GRAPHS, f"dom_{lab}"), "split_val_pos")
                   | named_pairs(os.path.join(GRAPHS, f"dom_{lab}"), "split_test_pos") for lab in labs}
    purged_cache: dict = {}

    def purged(lab):
        if lab not in purged_cache:
            purged_cache.clear()                                   # keep one held-out set in memory
            purged_cache[lab] = [load_train_only(os.path.join(GRAPHS, f"purged_{lab}", f"dom_{o}"), o,
                                                 drop_pairs=purge_pairs[lab]) for o in labs if o != lab]
        return purged_cache[lab]

    for seed in seeds:
        for lab in labs:
            if flt and flt not in lab:
                continue
            g, t = doms[lab], tasks[lab]
            specs = [("SPEC_AUG", lambda: train_condition(g, "BOTH", "T2", epochs=EPOCHS, seed=seed)),
                     ("LODO_PP2_AUG", lambda: train_multi_condition(purged(lab), "BOTH", "T2", epochs=EPOCHS_MULTI,
                                                                    seed=seed, balanced=True))]
            for name, fn in specs:
                p = os.path.join(SDIR, f"{lab}_{name}_s{seed}.npz")
                if os.path.exists(p):
                    continue
                t0 = time.time()
                _REF.clear()                                       # adjacency ids are reused across runs
                m = fn()
                s = {k: score_pairs(m, g, t[k]) for k in ("pos", "neg_rand", "neg_deg")}
                np.savez(p, **s)
                log(f"  seed={seed} {lab} {name}: rand={auc(s['pos'], s['neg_rand']):.3f} "
                    f"deg={auc(s['pos'], s['neg_deg']):.3f} ({time.time() - t0:.0f}s)")
    log("all done")


if __name__ == "__main__":
    main()
