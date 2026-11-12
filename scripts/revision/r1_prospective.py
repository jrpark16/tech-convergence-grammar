"""
Pseudo-prospective temporal hold-out on the full CPC network, aligned with
the general rollback protocol.

Training network: edges filed up to 2017. Validation positives: pairs
first reaching support 3 in 2018-2020. Test positives: pairs first reaching
support 3 in 2021-2023 (cutoff+4 to cutoff+6). All endpoint and support
rules follow rollback_split_v2.

Two families of metrics are reported with explicit denominators:
  sampled discrimination  test positives vs. an equal number of random
                          negatives, and vs. degree-matched negatives
                          (AUC, AP)
  full-candidate retrieval  every pair unlinked at the cutoff, with
                          validation positives removed (so that the
                          candidate set and the test set are the same as
                          in the sampled metrics): AUC, AP, precision@K,
                          recall@K and lift over the base rate
A secondary six-year realisation horizon (2018-2023, cumulative support 3)
is reported for screening use.

Models: the structural recipe (train_domain) and the main structural +
pair-feature recipe (train_condition, "BOTH", degree-matched training
negatives), five seeds each; heuristics CN, AA, Jaccard, PA.
Scores over the full candidate set are stored under output/scores_r1/prospective.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from r1_common import GRAPHS, RES, SCORES, SEEDS, MIN_SUPPORT, log
from transfer_v1 import (rollback_split_v2, load_domain, train_domain,
                         structural_features, _norm_adj, DEVICE)
from semantic_v1 import train_condition, semantic_pair_features
from hardtask_v1 import sample_negatives

CUT, VAL_UNTIL, TEST_UNTIL = 2017, 2020, 2023
LABEL = f"full_cpc_hist_cut{CUT}"
KS = [100, 500, 1000, 5000, 10000, 50000, 100000, 500000, 1000000]
BATCH = 2_000_000
SDIR = os.path.join(SCORES, "prospective")
os.makedirs(SDIR, exist_ok=True)


def dense_pairs(n: int, pairs: np.ndarray) -> np.ndarray:
    M = np.zeros((n, n), dtype=bool)
    if len(pairs):
        M[pairs[:, 0], pairs[:, 1]] = True
        M[pairs[:, 1], pairs[:, 0]] = True
    return M


def topk_metrics(score: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> list[dict]:
    """Precision/recall at K with random tie-breaking."""
    jitter = rng.random(len(score)).astype(np.float32)
    order = np.lexsort((jitter, -score))          # primary: -score, secondary: random
    hits = np.cumsum(y[order])
    npos = int(y.sum())
    out = []
    for K in KS:
        if K > len(score):
            continue
        out.append({"K": K, "precision": float(hits[K - 1] / K),
                    "recall": float(hits[K - 1] / npos)})
    return out


def full_metrics(score: np.ndarray, y: np.ndarray, base: float,
                 rng: np.random.Generator) -> list[dict]:
    rows = topk_metrics(score, y, rng)
    for r in rows:
        r["lift"] = r["precision"] / base
    rows.append({"K": np.nan, "auc_full": float(roc_auc_score(y, score)),
                 "ap_full": float(average_precision_score(y, score))})
    return rows


@torch.no_grad()
def model_scores_struct(model, x, P, ci, cj) -> np.ndarray:
    model.eval()
    h = model.encode(x, P)
    out = np.empty(len(ci), dtype=np.float32)
    for s in range(0, len(ci), BATCH):
        pr = torch.tensor(np.c_[ci[s:s + BATCH], cj[s:s + BATCH]], dtype=torch.long).to(DEVICE)
        out[s:s + BATCH] = model.score(h, pr).cpu().numpy()
    return out


def sem_features_fast(g: dict, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorised replica of semantic_pair_features using its cache."""
    cache = g["_sem"]
    nm, V, ref = cache["names"], cache["vecs"], cache["ref"]
    if "sec" not in cache:
        names = np.array([str(s) for s in nm])
        for key, k in (("sec", 1), ("cls", 3), ("sub", 4)):
            cache[key] = pd.factorize(pd.Series([s[:k] for s in names]))[0]
    same = [(cache[k][u] == cache[k][v]).astype(np.float32) for k in ("sec", "cls", "sub")]
    cos = np.einsum("ij,ij->i", V[u], V[v])
    cos_rank = (np.searchsorted(ref, cos) / max(len(ref), 1)).astype(np.float32)
    return np.c_[same[0], same[1], same[2], cos_rank].astype(np.float32)


@torch.no_grad()
def model_scores_both(model, g, x, P, ci, cj) -> np.ndarray:
    model.eval()
    h = model.encode(x, P)
    semantic_pair_features(g, np.array([[0, 1]]))        # populate cache
    out = np.empty(len(ci), dtype=np.float32)
    for s in range(0, len(ci), BATCH):
        u, v = ci[s:s + BATCH], cj[s:s + BATCH]
        sem = torch.tensor(sem_features_fast(g, u, v)).to(DEVICE)
        pr = torch.tensor(np.c_[u, v], dtype=torch.long).to(DEVICE)
        out[s:s + BATCH] = model.score(h, pr, sem).cpu().numpy()
    return out


def main():
    edges = pd.read_csv(os.path.join(GRAPHS, "full_cpc_hist", "edges_yearly.csv"))
    if not os.path.isdir(os.path.join(GRAPHS, LABEL)):
        log(f"creating split {LABEL}")
        print(rollback_split_v2(edges, LABEL, GRAPHS, cut=CUT,
                                val_until=VAL_UNTIL, test_until=TEST_UNTIL))
    g = load_domain(GRAPHS, LABEL)
    n, A = g["n"], g["A"].tocsr()
    Ad = A.toarray().astype(bool)
    log(f"train graph n={n:,} edges={int(Ad.sum() // 2):,}")

    # ---- candidate universe: all unlinked pairs at the cutoff -----------
    iu, ju = np.triu_indices(n, k=1)
    iu, ju = iu.astype(np.int32), ju.astype(np.int32)
    keep = ~Ad[iu, ju]
    ci, cj = iu[keep], ju[keep]
    del iu, ju, keep
    Vm = dense_pairs(n, g["val_pos"]); y_val = Vm[ci, cj]; del Vm
    Tm = dense_pairs(n, g["test_pos"]); y_test = Tm[ci, cj]; del Tm

    # six-year horizon: cumulative support over 2018-2023, both endpoints in train
    fut = (edges[(edges["year"] >= CUT + 1) & (edges["year"] <= TEST_UNTIL)]
           .groupby(["src", "dst"], as_index=False)["weight"].sum())
    fut = fut[fut["weight"] >= MIN_SUPPORT]
    idx = g["idx"]
    m6 = fut["src"].isin(idx) & fut["dst"].isin(idx)
    p6 = np.c_[fut.loc[m6, "src"].map(idx).values, fut.loc[m6, "dst"].map(idx).values]
    M6 = dense_pairs(n, p6); y6 = M6[ci, cj]; del M6
    y6 &= True                                    # pairs linked at cutoff are not candidates

    np.save(os.path.join(SDIR, "cand_i.npy"), ci)
    np.save(os.path.join(SDIR, "cand_j.npy"), cj)
    np.save(os.path.join(SDIR, "y_val.npy"), y_val)
    np.save(os.path.join(SDIR, "y_test.npy"), y_test)
    np.save(os.path.join(SDIR, "y_6yr.npy"), y6)

    proto = ~y_val                                # protocol universe excludes validation positives
    base_test = y_test[proto].mean()
    base_6 = y6.mean()
    meta = {"cutoff": CUT, "validation_window": [CUT + 1, VAL_UNTIL],
            "test_window": [VAL_UNTIL + 1, TEST_UNTIL], "n_nodes": int(n),
            "n_train_pairs": int(Ad.sum() // 2), "n_unlinked_pairs": int(len(ci)),
            "n_val_pos": int(y_val.sum()), "n_test_pos": int(y_test.sum()),
            "n_candidates_protocol": int(proto.sum()), "base_rate_test_window": float(base_test),
            "n_realised_6yr": int(y6.sum()), "base_rate_6yr": float(base_6)}
    json.dump(meta, open(os.path.join(RES, "prospective_r1_meta.json"), "w"), indent=1)
    log(f"candidates={len(ci):,} test_pos={meta['n_test_pos']:,} "
        f"base={base_test:.6f}; 6yr realised={meta['n_realised_6yr']:,} base={base_6:.6f}")

    # ---- sampled tasks ------------------------------------------------------
    up = sp.triu(A, k=1).tocoo()
    known = set(zip(up.row, up.col))
    for arr in (g["val_pos"], g["test_pos"]):
        known |= {(min(a, b), max(a, b)) for a, b in arr}
    neg_deg = sample_negatives(A, g["test_pos"], "degmatch", known, seed=42)
    tasks = {"rand": (g["test_pos"], g["test_neg"]), "deg": (g["test_pos"], neg_deg)}
    np.savez(os.path.join(SDIR, "sampled_pairs.npz"), pos=g["test_pos"],
             neg_rand=g["test_neg"], neg_deg=neg_deg)

    # ---- heuristics over all candidates -------------------------------------
    deg = np.asarray(A.sum(1)).ravel().astype(np.float32)
    Af = A.astype(np.float32)
    CN = (Af @ Af).toarray()
    inv = sp.diags((1.0 / np.log(np.maximum(deg, 2))).astype(np.float32))
    AA = (Af @ inv @ Af).toarray()
    heur = {}
    for name in ("CN", "AA", "Jaccard", "PA"):
        s = np.empty(len(ci), dtype=np.float32)
        for b in range(0, len(ci), BATCH):
            u, v = ci[b:b + BATCH], cj[b:b + BATCH]
            if name == "CN":
                s[b:b + BATCH] = CN[u, v]
            elif name == "AA":
                s[b:b + BATCH] = AA[u, v]
            elif name == "Jaccard":
                c = CN[u, v]; un = deg[u] + deg[v] - c
                s[b:b + BATCH] = np.where(un > 0, c / np.maximum(un, 1), 0)
            else:
                s[b:b + BATCH] = deg[u] * deg[v]
        heur[name] = s
        np.save(os.path.join(SDIR, f"{name}.npy"), s)
    del AA
    sampled_rows, full_rows = [], []

    def heur_pairs(name, pairs):
        u, v = pairs[:, 0], pairs[:, 1]
        if name == "CN":
            return CN[u, v]
        if name == "AA":
            inter = A[u].multiply(A[v])
            return np.asarray(inter @ (1.0 / np.log(np.maximum(deg, 2)))).ravel()
        if name == "Jaccard":
            c = CN[u, v]; un = deg[u] + deg[v] - c
            return np.where(un > 0, c / np.maximum(un, 1), 0)
        return deg[u] * deg[v]

    def add_sampled(model, seed, score_fn):
        for reg, (pos, neg) in tasks.items():
            sp_, sn_ = score_fn(pos), score_fn(neg)
            y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            s = np.r_[sp_, sn_]
            sampled_rows.append({"model": model, "seed": seed, "regime": reg,
                                 "n_pos": len(pos), "n_neg": len(neg),
                                 "auc": roc_auc_score(y, s), "ap": average_precision_score(y, s)})

    def add_full(model, seed, s):
        rng = np.random.default_rng(0)
        for hz, (mask, y, base) in {"test_window": (proto, y_test, base_test),
                                    "six_year": (np.ones(len(ci), bool), y6, base_6)}.items():
            for r in full_metrics(s[mask], y[mask], base, rng):
                full_rows.append({"model": model, "seed": seed, "horizon": hz, **r})

    for name in ("CN", "AA", "Jaccard", "PA"):
        add_sampled(name, -1, lambda p, nm=name: heur_pairs(nm, p))
        add_full(name, -1, heur[name])
        log(f"  {name}: P@100 (test window) = "
            f"{[r for r in full_rows if r['model']==name and r['horizon']=='test_window' and r['K']==100][0]['precision']:.3f}")
    del CN

    # ---- learned models -----------------------------------------------------
    x = torch.tensor(structural_features(A)).to(DEVICE)
    P = _norm_adj(A)
    g["_cache"] = {"x": x, "P": P}
    for seed in SEEDS:
        m = train_domain(g, epochs=300, seed=seed)
        s = model_scores_struct(m, x, P, ci, cj)
        np.save(os.path.join(SDIR, f"STRUCT_s{seed}.npy"), s)
        add_sampled("STRUCT", seed, lambda p: model_scores_struct(m, x, P, p[:, 0], p[:, 1]))
        add_full("STRUCT", seed, s)
        log(f"  STRUCT seed={seed}: AUC(rand)={sampled_rows[-2]['auc']:.4f} "
            f"P@100={[r for r in full_rows if r['model']=='STRUCT' and r['seed']==seed and r['horizon']=='test_window' and r['K']==100][0]['precision']:.3f}")

        mb = train_condition(g, "BOTH", "T2", epochs=300, seed=seed)
        s = model_scores_both(mb, g, x, P, ci, cj)
        np.save(os.path.join(SDIR, f"BOTH_s{seed}.npy"), s)
        add_sampled("BOTH", seed, lambda p: model_scores_both(mb, g, x, P, p[:, 0], p[:, 1]))
        add_full("BOTH", seed, s)
        log(f"  BOTH seed={seed}: AUC(rand)={sampled_rows[-2]['auc']:.4f} "
            f"P@100={[r for r in full_rows if r['model']=='BOTH' and r['seed']==seed and r['horizon']=='test_window' and r['K']==100][0]['precision']:.3f}")
        pd.DataFrame(sampled_rows).to_csv(os.path.join(RES, "prospective_r1_sampled.csv"),
                                          index=False, encoding="utf-8-sig")
        pd.DataFrame(full_rows).to_csv(os.path.join(RES, "prospective_r1_full.csv"),
                                       index=False, encoding="utf-8-sig")
    log("done")


if __name__ == "__main__":
    main()
