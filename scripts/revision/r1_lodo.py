"""
Leave-one-domain-out transfer under target-purged pre-training, with
pair-level score logging for paired statistical comparison.

For every held-out domain D and seed, trains and scores on D's fixed test
pairs (positives; random negatives; degree-matched negatives):

  SPEC         in-domain specialist (structural GNN + pair features, "BOTH")
  SPEC_STRUCT  in-domain specialist, structural GNN only
  SEM          in-domain pair-feature-only model (no GNN)
  MULTI11      joint pre-training on all eleven domain networks
  LODO         joint pre-training on the other ten networks (original design)
  LODO_STRUCT  as LODO, structural GNN only
  LODO_PP      as LODO, the ten networks rebuilt without any patent carrying
               a CPC code with D's prefixes (patent-level target purge)
  LODO_PP2     as LODO_PP, additionally removing every pair that is a
               validation or test positive of D from the ten training
               networks (patent- plus pair-level purge)
  LODO_NOICT   as LODO_PP, additionally removing every node in the ICT
               classes G06 and H04 (and their edges) from the ten
               pre-training networks

Scores are written to output/scores_r1/lodo/<D>_<model>_s<seed>.npz;
summary AUCs to output/results_r1/lodo_r1_raw.csv. Runs are resumable.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from r1_common import (DOMAINS, GRAPHS, RES, SCORES, SEEDS, ICT_PREFIXES, log,
                       load_train_only, named_pairs)
from transfer_v1 import load_domain, structural_features, _norm_adj, DEVICE
from semantic_v1 import (train_condition, train_multi_condition,
                         semantic_pair_features)
from hardtask_v1 import sample_negatives

EPOCHS, EPOCHS_MULTI = 300, 400
SDIR = os.path.join(SCORES, "lodo")
os.makedirs(SDIR, exist_ok=True)
RAW = os.path.join(RES, "lodo_r1_raw.csv")


def degmatch_negs(g: dict, seed: int = 42) -> np.ndarray:
    A = g["A"].tocoo()
    up = A.row < A.col
    known = set(zip(A.row[up], A.col[up]))
    for arr in (g["val_pos"], g["test_pos"]):
        known |= {(min(a, b), max(a, b)) for a, b in arr}
    return sample_negatives(g["A"].tocsr(), g["test_pos"], "degmatch",
                            known, seed=seed)


@torch.no_grad()
def score_pairs(model, g: dict, arr: np.ndarray) -> np.ndarray:
    """Pair scores of a trained model on graph g (mirrors eval_condition)."""
    cache = g.setdefault("_cache", {})
    if model.use_struct and "x" not in cache:
        cache["x"] = torch.tensor(structural_features(g["A"])).to(DEVICE)
        cache["P"] = _norm_adj(g["A"])
    model.eval()
    h = model.encode(cache.get("x"), cache.get("P")) if model.use_struct else None
    sem = torch.tensor(semantic_pair_features(g, arr)).to(DEVICE) \
        if model.use_sem else None
    return model.score(h, torch.tensor(arr, dtype=torch.long).to(DEVICE),
                       sem).cpu().numpy().astype(np.float32)


def heuristic_scores(A, pairs: np.ndarray) -> dict:
    A = A.tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    inv = 1.0 / np.log(np.maximum(deg, 2))
    u, v = pairs[:, 0], pairs[:, 1]
    inter = A[u].multiply(A[v])                      # rows: common neighbours
    cn = np.asarray(inter.sum(1)).ravel()
    aa = np.asarray(inter @ inv).ravel()
    uni = deg[u] + deg[v] - cn
    ja = np.where(uni > 0, cn / np.maximum(uni, 1), 0.0)
    pa = deg[u] * deg[v]
    return {"CN": cn.astype(np.float32), "AA": aa.astype(np.float32),
            "Jaccard": ja.astype(np.float32), "PA": pa.astype(np.float32)}


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos, neg]))


def save_scores(path: str, g: dict, task: dict, model) -> dict:
    s = {k: score_pairs(model, g, task[k]) for k in ("pos", "neg_rand", "neg_deg")}
    np.savez(path, **s)
    return s


def append_row(row: dict) -> None:
    df = pd.DataFrame([row])
    df.to_csv(RAW, mode="a", header=not os.path.exists(RAW), index=False,
              encoding="utf-8-sig")


def main():
    labs = list(DOMAINS)
    doms = {lab: load_domain(GRAPHS, f"dom_{lab}") for lab in labs}
    log(f"domains: {labs}")

    # fixed evaluation tasks and their heuristic scores
    tasks = {}
    for lab in labs:
        g = doms[lab]
        inv = {v: k for k, v in g["idx"].items()}
        neg_deg = degmatch_negs(g)
        tasks[lab] = {"pos": g["test_pos"], "neg_rand": g["test_neg"],
                      "neg_deg": neg_deg}
        p = os.path.join(SDIR, f"{lab}_pairs.npz")
        if not os.path.exists(p):
            names = np.array([inv[i] for i in range(g["n"])], dtype=object)
            np.savez(p, pos=g["test_pos"], neg_rand=g["test_neg"], neg_deg=neg_deg,
                     names=names)
            h = {k: heuristic_scores(g["A"], tasks[lab][k])
                 for k in ("pos", "neg_rand", "neg_deg")}
            np.savez(os.path.join(SDIR, f"{lab}_HEUR.npz"),
                     **{f"{m}_{k}": h[k][m] for k in h for m in h[k]})
            for m in ("CN", "AA", "Jaccard", "PA"):
                for reg in ("rand", "deg"):
                    append_row({"seed": -1, "domain": lab, "model": m, "regime": reg,
                                "auc": auc(h["pos"][m], h[f"neg_{reg}"][m])})
        log(f"  {lab}: test pos={len(g['test_pos'])} deg-negs={len(neg_deg)}")

    # pair-level purge sets (names) per held-out domain
    purge_pairs = {lab: named_pairs(os.path.join(GRAPHS, f"dom_{lab}"), "split_val_pos")
                   | named_pairs(os.path.join(GRAPHS, f"dom_{lab}"), "split_test_pos")
                   for lab in labs}

    def done(lab, model, seed):
        return os.path.exists(os.path.join(SDIR, f"{lab}_{model}_s{seed}.npz"))

    def record(lab, model, seed, g, task):
        p = os.path.join(SDIR, f"{lab}_{model}_s{seed}.npz")
        s = save_scores(p, g, task, model_obj[0])
        for reg in ("rand", "deg"):
            append_row({"seed": seed, "domain": lab, "model": model, "regime": reg,
                        "auc": auc(s["pos"], s[f"neg_{reg}"])})

    model_obj = [None]
    for seed in SEEDS:
        t0 = time.time()
        if not all(done(lab, "MULTI11", seed) for lab in labs):
            log(f"seed={seed}: MULTI11")
            model_obj[0] = train_multi_condition(list(doms.values()), "BOTH", "T2",
                                                 epochs=EPOCHS_MULTI, seed=seed,
                                                 balanced=True)
            for lab in labs:
                if not done(lab, "MULTI11", seed):
                    record(lab, "MULTI11", seed, doms[lab], tasks[lab])
        for lab in labs:
            g, t = doms[lab], tasks[lab]
            others = [o for o in labs if o != lab]
            specs = [("SPEC", lambda: train_condition(g, "BOTH", "T2", epochs=EPOCHS, seed=seed)),
                     ("SPEC_STRUCT", lambda: train_condition(g, "STRUCT", "T2", epochs=EPOCHS, seed=seed)),
                     ("SEM", lambda: train_condition(g, "SEM", "T2", epochs=EPOCHS, seed=seed)),
                     ("LODO", lambda: train_multi_condition([doms[o] for o in others], "BOTH", "T2",
                                                            epochs=EPOCHS_MULTI, seed=seed, balanced=True)),
                     ("LODO_STRUCT", lambda: train_multi_condition([doms[o] for o in others], "STRUCT", "T2",
                                                                   epochs=EPOCHS_MULTI, seed=seed, balanced=True)),
                     ("LODO_PP", lambda: train_multi_condition(
                         [load_train_only(os.path.join(GRAPHS, f"purged_{lab}", f"dom_{o}"), o)
                          for o in others], "BOTH", "T2", epochs=EPOCHS_MULTI, seed=seed, balanced=True)),
                     ("LODO_PP2", lambda: train_multi_condition(
                         [load_train_only(os.path.join(GRAPHS, f"purged_{lab}", f"dom_{o}"), o,
                                          drop_pairs=purge_pairs[lab])
                          for o in others], "BOTH", "T2", epochs=EPOCHS_MULTI, seed=seed, balanced=True)),
                     ("LODO_NOICT", lambda: train_multi_condition(
                         [load_train_only(os.path.join(GRAPHS, f"purged_{lab}", f"dom_{o}"), o,
                                          drop_node_prefixes=ICT_PREFIXES)
                          for o in others], "BOTH", "T2", epochs=EPOCHS_MULTI, seed=seed, balanced=True))]
            for name, fn in specs:
                if done(lab, name, seed):
                    continue
                model_obj[0] = fn()
                record(lab, name, seed, g, t)
            log(f"  seed={seed} {lab} done ({time.time() - t0:.0f}s elapsed)")
    log("all done")


if __name__ == "__main__":
    main()
