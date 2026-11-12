"""
Pseudo-prospective hold-out: one positive set for both metric families, and
a transferred model.

r1_prospective.py scored every unlinked pair of the 2017 network and
evaluated (i) sampled discrimination on all test positives of the temporal
split (pairs absent up to 2017 with support >= 3 in 2021-2023) and (ii)
full-candidate retrieval on the candidates that had not already reached
support three in the validation window (2018-2020). The second set of
positives is a subset of the first: a pair can reach support three in the
validation window and again in the test window. This script puts both
metric families on the same footing:

  candidates  pairs unlinked in the 2017 network that did not reach support
              three in 2018-2020
  positives   candidates that reach support three in 2021-2023

and recomputes sampled discrimination (equal numbers of random and of
degree-matched negatives drawn for exactly these positives) for every
scorer from the stored full-candidate scores. It also adds

  TRANSFER    the main recipe pre-trained on the eleven domain networks
              truncated at 2017 and applied, without retraining, to the
              full network (the other learned scorers of this experiment
              are trained on the full network itself)

Outputs: prospective_r2_meta.json, prospective_r2_sampled.csv,
prospective_r2_full.csv; scores TRANSFER_s<seed>.npy. Resumable.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from r1_common import DOMAINS, GRAPHS, RES, SCORES, SEEDS, log, graph_from_train_edges
from transfer_v1 import load_domain, structural_features, _norm_adj, DEVICE
from semantic_v1 import train_multi_condition
from hardtask_v1 import sample_negatives
from r1_prospective import LABEL, CUT, full_metrics, model_scores_both
from r1_lodo import EPOCHS_MULTI

SDIR = os.path.join(SCORES, "prospective")
IF_GRAPHS = GRAPHS
FAMILIES = ("STRUCT", "BOTH", "BOTH_T1", "TRANSFER")


def domain_graphs_at(cut: int) -> list[dict]:
    out = []
    for lab in DOMAINS:
        e = pd.read_csv(os.path.join(IF_GRAPHS, lab, "edges_yearly.csv"), dtype={"src": str, "dst": str})
        tr = e[e["year"] <= cut][["src", "dst"]].drop_duplicates()
        out.append(graph_from_train_edges(tr, lab))
    return out


def main():
    ci = np.load(os.path.join(SDIR, "cand_i.npy")); cj = np.load(os.path.join(SDIR, "cand_j.npy"))
    y_val = np.load(os.path.join(SDIR, "y_val.npy")); y_test = np.load(os.path.join(SDIR, "y_test.npy"))
    y6 = np.load(os.path.join(SDIR, "y_6yr.npy"))
    proto = ~y_val
    g = load_domain(GRAPHS, LABEL)
    n, A = g["n"], g["A"].tocsr()

    # ---- 1. transferred model: domain portfolio (cutoff 2017) -> full network -------------
    need = [s for s in SEEDS if not os.path.exists(os.path.join(SDIR, f"TRANSFER_s{s}.npy"))]
    if need:
        graphs = domain_graphs_at(CUT)
        log("domain portfolio at cutoff %d: %s" % (CUT, [(x["label"], x["n"], int(x["A"].nnz // 2)) for x in graphs]))
        x = torch.tensor(structural_features(A)).to(DEVICE)
        P = _norm_adj(A)
        g["_cache"] = {"x": x, "P": P}
        for seed in need:
            m = train_multi_condition(graphs, "BOTH", "T2", epochs=EPOCHS_MULTI, seed=seed, balanced=True)
            s = model_scores_both(m, g, x, P, ci, cj)
            np.save(os.path.join(SDIR, f"TRANSFER_s{seed}.npy"), s)
            log(f"  TRANSFER seed={seed} scored")
        del x, P
        torch.cuda.empty_cache()

    # ---- 2. one positive set for both metric families --------------------------------------
    pos_c = np.flatnonzero(y_test & proto)                    # candidate indices of the positives
    pos = np.c_[ci[pos_c], cj[pos_c]].astype(np.int64)
    up = sp.triu(A, k=1).tocoo()
    known = set(zip(up.row.tolist(), up.col.tolist()))
    for arr in (g["val_pos"], g["test_pos"]):
        known |= {(int(min(a, b)), int(max(a, b))) for a, b in arr}
    neg_deg = np.asarray(sample_negatives(A, pos, "degmatch", known, seed=42))
    rng = np.random.default_rng(42)
    seen, neg_rand = set(), []
    while len(neg_rand) < len(pos):
        a, b = rng.integers(0, n, size=2)
        if a == b:
            continue
        p = (int(min(a, b)), int(max(a, b)))
        if p in known or p in seen:
            continue
        seen.add(p); neg_rand.append(p)
    neg_rand = np.array(neg_rand, dtype=np.int64)
    IDX = np.full((n, n), -1, dtype=np.int32)
    IDX[ci, cj] = np.arange(len(ci), dtype=np.int32)

    def cidx(pairs):
        a, b = np.minimum(pairs[:, 0], pairs[:, 1]), np.maximum(pairs[:, 0], pairs[:, 1])
        k = IDX[a, b]
        assert (k >= 0).all(), "sampled pair outside the candidate set"
        return k

    sets = {"rand": cidx(neg_rand), "deg": cidx(neg_deg)}
    assert proto[sets["rand"]].all() and proto[sets["deg"]].all()
    assert not y_test[sets["rand"]].any() and not y_test[sets["deg"]].any()
    del IDX
    base_test = float(y_test[proto].mean()); base_6 = float(y6.mean())
    meta = {"cutoff": CUT, "n_unlinked_pairs": int(len(ci)),
            "n_reaching_support3_in_validation_window": int(y_val.sum()),
            "n_candidates": int(proto.sum()),
            "n_positives": int(len(pos_c)),
            "n_test_positives_of_split": int(y_test.sum()),
            "n_test_positives_already_realised_in_validation": int((y_test & y_val).sum()),
            "base_rate": base_test, "n_realised_6yr": int(y6.sum()), "base_rate_6yr": base_6,
            "n_neg_rand": int(len(neg_rand)), "n_neg_deg": int(len(neg_deg))}
    json.dump(meta, open(os.path.join(RES, "prospective_r2_meta.json"), "w"), indent=1)
    log(str(meta))

    files = [("CN", -1, "CN.npy"), ("AA", -1, "AA.npy"), ("Jaccard", -1, "Jaccard.npy"), ("PA", -1, "PA.npy")]
    for fam in FAMILIES:
        for s in SEEDS:
            f = f"{fam}_s{s}.npy"
            if os.path.exists(os.path.join(SDIR, f)):
                files.append((fam, s, f))
    srows, frows = [], []
    for model, seed, f in files:
        s = np.load(os.path.join(SDIR, f))
        sp_ = s[pos_c]
        for reg, k in sets.items():
            sn_ = s[k]
            y = np.r_[np.ones(len(sp_)), np.zeros(len(sn_))]
            sc = np.r_[sp_, sn_]
            srows.append({"model": model, "seed": seed, "regime": reg, "n_pos": len(sp_), "n_neg": len(sn_),
                          "auc": roc_auc_score(y, sc), "ap": average_precision_score(y, sc)})
        r = np.random.default_rng(0)                           # same tie-breaking stream as r1_prospective.py
        for hz, (mask, y, base) in {"test_window": (proto, y_test, base_test),
                                    "six_year": (np.ones(len(ci), bool), y6, base_6)}.items():
            for row in full_metrics(s[mask], y[mask], base, r):
                frows.append({"model": model, "seed": seed, "horizon": hz, **row})
        log(f"  {model} seed={seed}: AUC rand={srows[-2]['auc']:.4f} deg={srows[-1]['auc']:.4f}")
        pd.DataFrame(srows).to_csv(os.path.join(RES, "prospective_r2_sampled.csv"), index=False, encoding="utf-8")
        pd.DataFrame(frows).to_csv(os.path.join(RES, "prospective_r2_full.csv"), index=False, encoding="utf-8")
    S = pd.DataFrame(srows)
    print(S.groupby(["model", "regime"])[["auc", "ap"]].mean().unstack("regime").round(4).to_string())
    F = pd.DataFrame(frows)
    print(F[(F.horizon == "test_window") & F.K.isin([100, 1000, 10000])]
          .groupby(["model", "K"])["precision"].mean().unstack("K").round(4).to_string())
    log("all done")


if __name__ == "__main__":
    main()
