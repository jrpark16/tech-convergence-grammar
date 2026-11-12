"""
Thin-record experiment: does a transferred model help when the target
domain has accumulated few patents?

For each domain D the training network (patents filed up to 2012) is
rebuilt from a random fraction f of D's training patents (nested samples,
f = 2%, 5%, 10%, 25%, 50%), which mimics a field at an earlier stage of
accumulation while the evaluation period is held fixed. On every thinned
network two models are compared on identical pairs:

  SPEC_THIN  the main recipe trained on the thinned network itself
  TRANSFER   the main recipe pre-trained on the other ten networks under
             the patent- and pair-level purge (full size), applied to the
             thinned network without retraining

Positives are D's test positives of the main protocol (absent from D's full
training network, support >= 3 in 2016-2018) whose two endpoints exist in
the thinned network. Negatives (random and degree-matched on the thinned
network) exclude every pair linked in D's full training network or realised
in the validation or test window, so that they are true negatives.

Output: output/results_r1/thin_r1_raw.csv, thin_r1_summary.csv. Resumable.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from r1_common import (DOMAINS, GRAPHS, RES, SEEDS, CUT, log, load_cpc_base, domain_ids, named_pairs,
                       load_train_only, graph_from_train_edges)
from semantic_v1 import train_condition, train_multi_condition
from hardtask_v1 import sample_negatives
from r1_build_purged import explode_pairs
from r1_lodo import auc, score_pairs, heuristic_scores, EPOCHS, EPOCHS_MULTI

FRACS = [0.02, 0.05, 0.10, 0.25, 0.50]
RAW = os.path.join(RES, "thin_r1_raw.csv")
MIN_POS = 200


def thin_task(g: dict, known_names: set, pos_names: list, seed: int = 42) -> dict | None:
    idx = g["idx"]
    pos = np.array([(idx[a], idx[b]) for a, b in pos_names if a in idx and b in idx], dtype=np.int64)
    if len(pos) < MIN_POS:
        return None
    known = {(min(idx[a], idx[b]), max(idx[a], idx[b])) for a, b in known_names if a in idx and b in idx}
    neg_deg = np.asarray(sample_negatives(g["A"].tocsr(), pos, "degmatch", known, seed=seed))
    rng = np.random.default_rng(seed)
    seen, neg_rand, n = set(), [], g["n"]
    guard = 0
    while len(neg_rand) < len(pos) and guard < 200 * len(pos):
        a, b = rng.integers(0, n, size=2); guard += 1
        if a == b:
            continue
        p = (int(min(a, b)), int(max(a, b)))
        if p in known or p in seen:
            continue
        seen.add(p); neg_rand.append(p)
    return {"pos": pos, "neg_rand": np.array(neg_rand, dtype=np.int64), "neg_deg": neg_deg}


def main():
    done = set()
    if os.path.exists(RAW):
        d = pd.read_csv(RAW)
        done = set(zip(d.domain, d.seed))
    labs = list(DOMAINS)
    log("loading CPC base table")
    cpc = load_cpc_base()
    purge_pairs = {lab: named_pairs(os.path.join(GRAPHS, f"dom_{lab}"), "split_val_pos")
                   | named_pairs(os.path.join(GRAPHS, f"dom_{lab}"), "split_test_pos") for lab in labs}
    for lab in labs:
        if all((lab, s) in done for s in SEEDS):
            continue
        t0 = time.time()
        ids = domain_ids(cpc, DOMAINS[lab])
        pairs = explode_pairs(cpc, ids)
        pairs = pairs[pairs["year"] <= CUT]
        pairs["src"] = pairs["src"].astype(str); pairs["dst"] = pairs["dst"].astype(str)
        pats = np.array(sorted(pairs["appln_id"].unique()))
        perm = np.random.default_rng(42).permutation(len(pats))
        d_dir = os.path.join(GRAPHS, f"dom_{lab}")
        full_tr = named_pairs(d_dir, "train_edges")
        pos_names = sorted(named_pairs(d_dir, "split_test_pos"))
        known_names = full_tr | purge_pairs[lab]
        thin = {}
        for f in FRACS:
            keep = set(pats[perm[: max(1, int(round(f * len(pats))))]])
            tr = pairs[pairs["appln_id"].isin(keep)][["src", "dst"]].drop_duplicates()
            if len(tr) < 200:
                continue
            g = graph_from_train_edges(tr, f"{lab}_thin{f}")
            task = thin_task(g, known_names, pos_names)
            if task is None:
                continue
            h = {k: heuristic_scores(g["A"], task[k]) for k in task}
            thin[f] = (g, task, h, len(keep), len(tr))
            log(f"  {lab} f={f}: patents={len(keep):,} nodes={g['n']:,} edges={len(tr):,} pos={len(task['pos']):,}")
        del pairs
        others = [load_train_only(os.path.join(GRAPHS, f"purged_{lab}", f"dom_{o}"), o,
                                  drop_pairs=purge_pairs[lab]) for o in labs if o != lab]
        for seed in SEEDS:
            if (lab, seed) in done:
                continue
            rows = []
            m_tr = train_multi_condition(others, "BOTH", "T2", epochs=EPOCHS_MULTI, seed=seed, balanced=True)
            for f, (g, task, h, n_pat, n_edges) in thin.items():
                m_sp = train_condition(g, "BOTH", "T2", epochs=EPOCHS, seed=seed)
                sc = {"SPEC_THIN": {k: score_pairs(m_sp, g, task[k]) for k in task},
                      "TRANSFER": {k: score_pairs(m_tr, g, task[k]) for k in task},
                      "CN": {k: h[k]["CN"] for k in task}, "AA": {k: h[k]["AA"] for k in task}}
                for model, s in sc.items():
                    for reg in ("rand", "deg"):
                        rows.append({"domain": lab, "frac": f, "seed": seed, "model": model, "regime": reg,
                                     "n_patents": n_pat, "n_nodes": g["n"], "n_train_edges": n_edges,
                                     "n_pos": len(task["pos"]), "auc": auc(s["pos"], s[f"neg_{reg}"])})
            pd.DataFrame(rows).to_csv(RAW, mode="a", header=not os.path.exists(RAW), index=False, encoding="utf-8")
            log(f"  {lab} seed={seed} done ({time.time() - t0:.0f}s)")
    d = pd.read_csv(RAW)
    s = (d.groupby(["domain", "frac", "model", "regime"])
         .agg(auc_mean=("auc", "mean"), auc_sd=("auc", "std"), n_seeds=("seed", "nunique"),
              n_patents=("n_patents", "first"), n_nodes=("n_nodes", "first"),
              n_train_edges=("n_train_edges", "first"), n_pos=("n_pos", "first")).reset_index())
    s.to_csv(os.path.join(RES, "thin_r1_summary.csv"), index=False, encoding="utf-8")
    pv = s.pivot_table(index=["regime", "frac"], columns="model", values="auc_mean")
    print(pv.round(4).to_string())
    log("all done")


if __name__ == "__main__":
    main()
