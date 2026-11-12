"""
Does an index-based supervised learner transfer across domains as well?

r1_gbm.py trains gradient-boosted trees on classical link-prediction indices
in-domain. This script asks whether the transfer result depends on the graph
neural network: the same learner is pre-trained on the other ten networks
under the patent- and pair-level purge and applied to the held-out domain
without retraining.

Raw index values (counts) are not comparable between networks of different
density, so every index is expressed as its rank among the index values of
the linked pairs of the same network (a reference available without labels
in any network), the analogue of the within-graph rank normalisation used
by the graph model.

  GBM_RANK        in-domain learner on the five rank-normalised indices
  LODO_PP2_GBM    the same learner pre-trained on the ten other networks
                  (purged), domain-balanced, applied to the held-out domain

Scores: output/scores_r1/lodo/<D>_<model>_s<seed>.npz. Resumable.
"""

from __future__ import annotations

import os
import time

import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier

from r1_common import DOMAINS, GRAPHS, SCORES, SEEDS, log, load_train_only, named_pairs
from transfer_v1 import load_domain
from semantic_v1 import _mp_split
from hardtask_v1 import sample_negatives
from r1_lodo import degmatch_negs, auc
from r1_gbm import index_features

SDIR = os.path.join(SCORES, "lodo")
N_REF = 20000


def rank_features(A, pairs: np.ndarray, seed: int = 0) -> np.ndarray:
    """Index features of `pairs`, each expressed as its rank among the same index
    computed on (a sample of) the linked pairs of the network."""
    up = sp.triu(A, k=1).tocoo()
    rng = np.random.default_rng(seed)
    k = min(N_REF, len(up.row))
    sel = rng.choice(len(up.row), k, replace=False)
    ref = np.sort(index_features(A, np.c_[up.row[sel], up.col[sel]]), axis=0)
    X = index_features(A, pairs)
    out = np.empty_like(X)
    for j in range(X.shape[1]):
        lo = np.searchsorted(ref[:, j], X[:, j], side="left")
        hi = np.searchsorted(ref[:, j], X[:, j], side="right")
        out[:, j] = (lo + hi) / (2.0 * len(ref))
    return out


def train_set(g: dict, seed: int):
    A_mp, pos, _ = _mp_split(g, 0.15, seed)
    known = set(map(tuple, np.sort(np.array(A_mp.nonzero()).T, axis=1)))
    neg = np.asarray(sample_negatives(A_mp, pos, "degmatch", known, seed=seed))
    return rank_features(A_mp, pos), rank_features(A_mp, neg)


def fit(Xp, Xn, seed):
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=seed)
    clf.fit(np.r_[Xp, Xn], np.r_[np.ones(len(Xp)), np.zeros(len(Xn))])
    return clf


def main():
    labs = list(DOMAINS)
    doms = {lab: load_domain(GRAPHS, f"dom_{lab}") for lab in labs}
    tasks = {lab: {"pos": g["test_pos"], "neg_rand": g["test_neg"], "neg_deg": degmatch_negs(g)}
             for lab, g in doms.items()}
    Xte = {lab: {k: rank_features(doms[lab]["A"], tasks[lab][k]) for k in tasks[lab]} for lab in labs}
    purge_pairs = {lab: named_pairs(os.path.join(GRAPHS, f"dom_{lab}"), "split_val_pos")
                   | named_pairs(os.path.join(GRAPHS, f"dom_{lab}"), "split_test_pos") for lab in labs}
    for lab in labs:
        others = None
        for seed in SEEDS:
            t0 = time.time()
            out = {}
            p_in = os.path.join(SDIR, f"{lab}_GBM_RANK_s{seed}.npz")
            if not os.path.exists(p_in):
                Xp, Xn = train_set(doms[lab], seed)
                clf = fit(Xp, Xn, seed)
                s = {k: clf.predict_proba(Xte[lab][k])[:, 1].astype(np.float32) for k in Xte[lab]}
                np.savez(p_in, **s)
                out["in"] = (auc(s["pos"], s["neg_rand"]), auc(s["pos"], s["neg_deg"]))
            p_tr = os.path.join(SDIR, f"{lab}_LODO_PP2_GBM_s{seed}.npz")
            if not os.path.exists(p_tr):
                if others is None:
                    others = [load_train_only(os.path.join(GRAPHS, f"purged_{lab}", f"dom_{o}"), o,
                                              drop_pairs=purge_pairs[lab]) for o in labs if o != lab]
                sets = [train_set(g, seed) for g in others]
                k = min(len(a) for a, _ in sets)                       # domain-balanced pooling
                rng = np.random.default_rng(seed)
                Xp = np.vstack([a[rng.choice(len(a), k, replace=False)] for a, _ in sets])
                Xn = np.vstack([b[rng.choice(len(b), min(k, len(b)), replace=False)] for _, b in sets])
                clf = fit(Xp, Xn, seed)
                s = {kk: clf.predict_proba(Xte[lab][kk])[:, 1].astype(np.float32) for kk in Xte[lab]}
                np.savez(p_tr, **s)
                out["tr"] = (auc(s["pos"], s["neg_rand"]), auc(s["pos"], s["neg_deg"]))
            if out:
                log(f"  {lab} seed={seed}: " + " | ".join(f"{k} rand={v[0]:.3f} deg={v[1]:.3f}" for k, v in out.items())
                    + f" ({time.time() - t0:.0f}s)")
    log("all done")


if __name__ == "__main__":
    main()
