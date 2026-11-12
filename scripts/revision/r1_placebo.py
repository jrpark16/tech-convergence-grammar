"""
Placebo purge: is the gain of the purged held-out models specific to
removing the held-out domain's patents?

The held-out model pre-trained on patent-purged networks (LODO_PP) is
slightly more accurate than the one pre-trained on the networks as built
(LODO), although it has seen less. Two readings are possible: removing the
patents shared with the held-out domain helps in itself, or removing any
equal number of patents helps. For every held-out domain D and every other
domain O, the placebo removes from O's network as many patents as the real
purge removes (|O and D|), drawn at random among the patents of O that do
NOT carry D's codes, and rebuilds O's training network. The held-out model
is then pre-trained on the ten placebo networks exactly as LODO_PP is.

  LODO_PLACEBO  main recipe pre-trained on the ten placebo networks

Networks: output/graphs/placebo_<D>/dom_<O>/train_edges.csv
Scores:   output/scores_r1/lodo/<D>_LODO_PLACEBO_s<seed>.npz. Resumable.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from r1_common import DOMAINS, GRAPHS, RES, SCORES, SEEDS, CUT, log, load_cpc_base, domain_ids, load_train_only
from transfer_v1 import load_domain
from semantic_v1 import train_multi_condition
from r1_build_purged import explode_pairs
from r1_lodo import degmatch_negs, auc, score_pairs, EPOCHS_MULTI

SDIR = os.path.join(SCORES, "lodo")


def build():
    labs = list(DOMAINS)
    if all(os.path.exists(os.path.join(GRAPHS, f"placebo_{D}", f"dom_{O}", "train_edges.csv"))
           for D in labs for O in labs if O != D):
        return
    log("loading CPC base table")
    cpc = load_cpc_base()
    mem = {lab: domain_ids(cpc, DOMAINS[lab]) for lab in labs}
    union_ids = set().union(*mem.values())
    log(f"exploding pairs for {len(union_ids):,} patents")
    pairs = explode_pairs(cpc, union_ids)
    pairs = pairs[pairs["year"] <= CUT]
    pid = pairs["appln_id"]
    rng = np.random.default_rng(42)
    rows = []
    for D in labs:
        for O in labs:
            if O == D:
                continue
            n_drop = len(mem[O] & mem[D])
            pool = np.array(sorted(mem[O] - mem[D]))
            drop = set(rng.choice(pool, size=min(n_drop, len(pool)), replace=False).tolist()) if n_drop else set()
            keep = (pid.isin(mem[O]) & ~pid.isin(drop)).values
            train = (pairs[keep].groupby(["src", "dst"], observed=True).size().reset_index(name="weight"))
            out = os.path.join(GRAPHS, f"placebo_{D}", f"dom_{O}")
            os.makedirs(out, exist_ok=True)
            train.to_csv(f"{out}/train_edges.csv", index=False, encoding="utf-8-sig")
            rows.append({"held_out": D, "domain": O, "n_patents_original": len(mem[O]), "n_patents_removed": len(drop),
                         "n_train_edges_placebo": len(train)})
        log(f"  placebo networks for held-out {D} written")
    pd.DataFrame(rows).to_csv(os.path.join(RES, "placebo_network_sizes.csv"), index=False, encoding="utf-8-sig")


def main():
    build()
    labs = list(DOMAINS)
    doms = {lab: load_domain(GRAPHS, f"dom_{lab}") for lab in labs}
    tasks = {lab: {"pos": g["test_pos"], "neg_rand": g["test_neg"], "neg_deg": degmatch_negs(g)}
             for lab, g in doms.items()}
    for seed in SEEDS:
        for lab in labs:
            p = os.path.join(SDIR, f"{lab}_LODO_PLACEBO_s{seed}.npz")
            if os.path.exists(p):
                continue
            t0 = time.time()
            graphs = [load_train_only(os.path.join(GRAPHS, f"placebo_{lab}", f"dom_{o}"), o) for o in labs if o != lab]
            m = train_multi_condition(graphs, "BOTH", "T2", epochs=EPOCHS_MULTI, seed=seed, balanced=True)
            g, t = doms[lab], tasks[lab]
            s = {k: score_pairs(m, g, t[k]) for k in ("pos", "neg_rand", "neg_deg")}
            np.savez(p, **s)
            log(f"  seed={seed} {lab}: rand={auc(s['pos'], s['neg_rand']):.3f} deg={auc(s['pos'], s['neg_deg']):.3f} "
                f"({time.time() - t0:.0f}s)")
    log("all done")


if __name__ == "__main__":
    main()
