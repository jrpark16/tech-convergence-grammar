"""
Index-based supervised benchmarks (an alternative forecasting approach).

The convergence-forecasting literature that precedes graph neural networks
scores candidate pairs with proximity indices and combines them in a
supervised learner (e.g. Kim et al., 2019; Lee et al., 2021). This script
runs that approach in-domain, on the same test pairs as every other model:

  GBM_IDX     gradient-boosted trees on five classical link-prediction
              indices (common neighbours, Adamic-Adar, resource allocation,
              Jaccard, preferential attachment)
  GBM_IDXSEM  the same with the four pair-level features of the main recipe
              (same section / class / subclass, co-occurrence cosine rank)

Training mirrors the specialists: 15% of the training edges are held out as
positive examples, indices are computed on the remaining graph, and the
negatives are degree-matched. Scores go to
output/scores_r1/lodo/<D>_<model>_s<seed>.npz. The run is resumable.
"""

from __future__ import annotations

import os
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from r1_common import DOMAINS, GRAPHS, SCORES, SEEDS, log               # adds src to sys.path
from transfer_v1 import load_domain
from semantic_v1 import _mp_split, semantic_pair_features
from hardtask_v1 import sample_negatives
from r1_lodo import degmatch_negs, auc

SDIR = os.path.join(SCORES, "lodo")


def index_features(A, pairs: np.ndarray) -> np.ndarray:
    A = A.tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    inv_log = 1.0 / np.log(np.maximum(deg, 2))
    inv_deg = 1.0 / np.maximum(deg, 1)
    u, v = pairs[:, 0], pairs[:, 1]
    inter = A[u].multiply(A[v])
    cn = np.asarray(inter.sum(1)).ravel()
    aa = np.asarray(inter @ inv_log).ravel()
    ra = np.asarray(inter @ inv_deg).ravel()
    uni = deg[u] + deg[v] - cn
    ja = np.where(uni > 0, cn / np.maximum(uni, 1), 0.0)
    pa = deg[u] * deg[v]
    return np.c_[cn, aa, ra, ja, pa].astype(np.float32)


def main():
    labs = list(DOMAINS)
    for lab in labs:
        g = load_domain(GRAPHS, f"dom_{lab}")
        task = {"pos": g["test_pos"], "neg_rand": g["test_neg"], "neg_deg": degmatch_negs(g)}
        Xte = {k: np.c_[index_features(g["A"], task[k]), semantic_pair_features(g, task[k])] for k in task}
        for seed in SEEDS:
            if all(os.path.exists(os.path.join(SDIR, f"{lab}_{m}_s{seed}.npz")) for m in ("GBM_IDX", "GBM_IDXSEM")):
                continue
            t0 = time.time()
            A_mp, pos, _ = _mp_split(g, 0.15, seed)
            known = set(map(tuple, np.sort(np.array(A_mp.nonzero()).T, axis=1)))
            neg = sample_negatives(A_mp, pos, "degmatch", known, seed=seed)
            g_mp = {**g, "A": A_mp}
            tr_pairs = np.r_[pos, neg]
            y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            Xtr = np.c_[index_features(A_mp, tr_pairs), semantic_pair_features(g_mp, tr_pairs)]
            out = {}
            for name, cols in (("GBM_IDX", slice(0, 5)), ("GBM_IDXSEM", slice(0, 9))):
                clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=seed)
                clf.fit(Xtr[:, cols], y)
                s = {k: clf.predict_proba(Xte[k][:, cols])[:, 1].astype(np.float32) for k in Xte}
                np.savez(os.path.join(SDIR, f"{lab}_{name}_s{seed}.npz"), **s)
                out[name] = (auc(s["pos"], s["neg_rand"]), auc(s["pos"], s["neg_deg"]))
            log(f"  {lab} seed={seed}: IDX rand={out['GBM_IDX'][0]:.3f} deg={out['GBM_IDX'][1]:.3f} | "
                f"IDX+SEM rand={out['GBM_IDXSEM'][0]:.3f} deg={out['GBM_IDXSEM'][1]:.3f} ({time.time() - t0:.0f}s)")
    log("all done")


if __name__ == "__main__":
    main()
