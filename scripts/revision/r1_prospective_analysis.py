"""
Secondary analyses of the pseudo-prospective hold-out from the stored
full-candidate scores (output/scores_r1/prospective).

  1. Hybrid re-ranking: the learned model re-orders the top-20,000 candidates
     of the common-neighbour ranking (and vice versa); precision@K.
  2. Degree profile of the top-K candidates of each scorer: median endpoint
     degree and median common-neighbour count, which explains where the
     heuristics' advantage at the extreme top comes from.
  3. An additional learned model trained with random (rather than
     degree-matched) negatives, to show that the top-rank behaviour follows
     the training regime: BOTH_T1 (five seeds).
  4. Lift curves (precision/base rate against K) for the figure.

Outputs: prospective_r1_hybrid.csv, prospective_r1_topk_profile.csv,
         prospective_r1_lift_curves.csv, and BOTH_T1 rows appended to
         prospective_r1_sampled.csv / prospective_r1_full.csv
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from r1_common import GRAPHS, RES, SCORES, SEEDS, log
from transfer_v1 import load_domain, structural_features, _norm_adj, DEVICE
from semantic_v1 import train_condition
from r1_prospective import (LABEL, KS, full_metrics, model_scores_both, dense_pairs)

SDIR = os.path.join(SCORES, "prospective")
POOL = 20000


def main():
    meta = json.load(open(os.path.join(RES, "prospective_r1_meta.json")))
    ci = np.load(os.path.join(SDIR, "cand_i.npy"))
    cj = np.load(os.path.join(SDIR, "cand_j.npy"))
    y_val = np.load(os.path.join(SDIR, "y_val.npy"))
    y_test = np.load(os.path.join(SDIR, "y_test.npy"))
    y6 = np.load(os.path.join(SDIR, "y_6yr.npy"))
    proto = ~y_val
    base_test, base_6 = meta["base_rate_test_window"], meta["base_rate_6yr"]

    g = load_domain(GRAPHS, LABEL)
    A = g["A"].tocsr()
    deg = np.asarray(A.sum(1)).ravel()

    scorers = {n: np.load(os.path.join(SDIR, f"{n}.npy")) for n in ("CN", "AA", "Jaccard", "PA")}
    for m in ("STRUCT", "BOTH", "BOTH_T1", "TRANSFER"):
        for s in SEEDS:
            p = os.path.join(SDIR, f"{m}_s{s}.npy")
            if os.path.exists(p):
                scorers[f"{m}_s{s}"] = np.load(p)

    # ---- 3. random-negative training variant ------------------------------
    sampled = pd.read_csv(os.path.join(RES, "prospective_r1_sampled.csv"))
    full = pd.read_csv(os.path.join(RES, "prospective_r1_full.csv"))
    if not all(os.path.exists(os.path.join(SDIR, f"BOTH_T1_s{s}.npy")) for s in SEEDS):
        x = torch.tensor(structural_features(A)).to(DEVICE)
        P = _norm_adj(A)
        g["_cache"] = {"x": x, "P": P}
        sp_ = np.load(os.path.join(SDIR, "sampled_pairs.npz"))
        tasks = {"rand": (sp_["pos"], sp_["neg_rand"]), "deg": (sp_["pos"], sp_["neg_deg"])}
        rows_s, rows_f = [], []
        for seed in SEEDS:
            m = train_condition(g, "BOTH", "T1", epochs=300, seed=seed)
            s = model_scores_both(m, g, x, P, ci, cj)
            np.save(os.path.join(SDIR, f"BOTH_T1_s{seed}.npy"), s)
            scorers[f"BOTH_T1_s{seed}"] = s
            for reg, (pos, neg) in tasks.items():
                a = model_scores_both(m, g, x, P, pos[:, 0], pos[:, 1])
                b = model_scores_both(m, g, x, P, neg[:, 0], neg[:, 1])
                y = np.r_[np.ones(len(a)), np.zeros(len(b))]
                rows_s.append({"model": "BOTH_T1", "seed": seed, "regime": reg, "n_pos": len(a),
                               "n_neg": len(b), "auc": roc_auc_score(y, np.r_[a, b]),
                               "ap": average_precision_score(y, np.r_[a, b])})
            rng = np.random.default_rng(0)
            for hz, (mask, y, base) in {"test_window": (proto, y_test, base_test),
                                        "six_year": (np.ones(len(ci), bool), y6, base_6)}.items():
                for r in full_metrics(s[mask], y[mask], base, rng):
                    rows_f.append({"model": "BOTH_T1", "seed": seed, "horizon": hz, **r})
            log(f"  BOTH_T1 seed={seed}: AUC(rand)={rows_s[-2]['auc']:.4f} deg={rows_s[-1]['auc']:.4f}")
        sampled = pd.concat([sampled, pd.DataFrame(rows_s)], ignore_index=True)
        full = pd.concat([full, pd.DataFrame(rows_f)], ignore_index=True)
        sampled.to_csv(os.path.join(RES, "prospective_r1_sampled.csv"), index=False, encoding="utf-8-sig")
        full.to_csv(os.path.join(RES, "prospective_r1_full.csv"), index=False, encoding="utf-8-sig")

    # ---- 1. hybrid re-ranking -------------------------------------------------
    rng = np.random.default_rng(0)
    jitter = rng.random(len(ci)).astype(np.float32)
    hyb_rows, prof_rows, lift_rows = [], [], []
    idx_proto = np.flatnonzero(proto)
    for hz, (sel, y) in {"test_window": (idx_proto, y_test), "six_year": (np.arange(len(ci)), y6)}.items():
        order_cn = sel[np.lexsort((jitter[sel], -scorers["CN"][sel]))]
        pool = order_cn[:POOL]
        for name, s in scorers.items():
            if name in ("CN", "AA", "Jaccard", "PA"):
                continue
            re = pool[np.lexsort((jitter[pool], -s[pool]))]
            hits = np.cumsum(y[re])
            for K in (100, 500, 1000, 5000):
                hyb_rows.append({"horizon": hz, "scheme": f"CN_top{POOL}_reranked_by_{name}", "K": K,
                                 "precision": hits[K - 1] / K})
        # model shortlist re-ranked by CN
        for name, s in scorers.items():
            if name.startswith(("BOTH_s", "STRUCT_s", "TRANSFER_s")):
                order_m = sel[np.lexsort((jitter[sel], -s[sel]))][:POOL]
                re = order_m[np.lexsort((jitter[order_m], -scorers["CN"][order_m]))]
                hits = np.cumsum(y[re])
                for K in (100, 500, 1000, 5000):
                    hyb_rows.append({"horizon": hz, "scheme": f"{name}_top{POOL}_reranked_by_CN", "K": K,
                                     "precision": hits[K - 1] / K})
        # ---- 2. degree profile and 4. lift curves ------------------------------
        for name, s in scorers.items():
            order = sel[np.lexsort((jitter[sel], -s[sel]))]
            for K in (100, 1000, 10000, 100000):
                top = order[:K]
                prof_rows.append({"horizon": hz, "scorer": name, "K": K,
                                  "median_min_degree": float(np.median(np.minimum(deg[ci[top]], deg[cj[top]]))),
                                  "median_max_degree": float(np.median(np.maximum(deg[ci[top]], deg[cj[top]]))),
                                  "median_common_neighbours": float(np.median(scorers["CN"][top])),
                                  "precision": float(y[top].mean())})
            hits = np.cumsum(y[order])
            base = y[sel].mean()
            for K in np.unique(np.round(np.logspace(2, np.log10(len(order)), 40)).astype(int)):
                lift_rows.append({"horizon": hz, "scorer": name, "K": int(K),
                                  "precision": float(hits[K - 1] / K),
                                  "recall": float(hits[K - 1] / y[sel].sum()),
                                  "lift": float(hits[K - 1] / K / base)})
        log(f"{hz}: hybrid/profile/lift done")

    pd.DataFrame(hyb_rows).to_csv(os.path.join(RES, "prospective_r1_hybrid.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(prof_rows).to_csv(os.path.join(RES, "prospective_r1_topk_profile.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(lift_rows).to_csv(os.path.join(RES, "prospective_r1_lift_curves.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    H = pd.DataFrame(hyb_rows)
    H["family"] = H["scheme"].str.replace(r"_s\d+", "", regex=True)
    print(H.groupby(["horizon", "family", "K"])["precision"].mean().unstack("K").round(4))
    Pf = pd.DataFrame(prof_rows)
    Pf["family"] = Pf["scorer"].str.replace(r"_s\d+", "", regex=True)
    print(Pf[Pf.horizon == "test_window"].groupby(["family", "K"])[["median_min_degree", "median_common_neighbours", "precision"]].mean().round(3))


if __name__ == "__main__":
    main()
