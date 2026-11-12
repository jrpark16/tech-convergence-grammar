"""
Training-budget check for the in-domain specialist.

The specialist of the main comparison is trained for 300 epochs; joint
multi-domain pre-training runs for 400 epochs, each visiting every training
graph. To rule out that the specialist is an under-trained comparator, the
main-recipe specialist is retrained with 400 and with 1,200 epochs, all
else unchanged, and scored on the same test pairs.

  SPEC_E400   in-domain specialist, 400 epochs
  SPEC_E1200  in-domain specialist, 1,200 epochs

Scores: output/scores_r1/lodo/<D>_<model>_s<seed>.npz. Resumable.
"""

from __future__ import annotations

import os
import time

import numpy as np

from r1_common import DOMAINS, GRAPHS, SCORES, SEEDS, log                # adds src to sys.path
from transfer_v1 import load_domain
from semantic_v1 import train_condition
from r1_lodo import degmatch_negs, auc, score_pairs

SDIR = os.path.join(SCORES, "lodo")
BUDGETS = {"SPEC_E400": 400, "SPEC_E1200": 1200}


def main():
    labs = list(DOMAINS)
    doms = {lab: load_domain(GRAPHS, f"dom_{lab}") for lab in labs}
    tasks = {lab: {"pos": g["test_pos"], "neg_rand": g["test_neg"], "neg_deg": degmatch_negs(g)}
             for lab, g in doms.items()}
    for seed in SEEDS:
        t0 = time.time()
        for lab in labs:
            g, t = doms[lab], tasks[lab]
            out = {}
            for name, ep in BUDGETS.items():
                p = os.path.join(SDIR, f"{lab}_{name}_s{seed}.npz")
                if os.path.exists(p):
                    continue
                m = train_condition(g, "BOTH", "T2", epochs=ep, seed=seed)
                s = {k: score_pairs(m, g, t[k]) for k in ("pos", "neg_rand", "neg_deg")}
                np.savez(p, **s)
                out[name] = (auc(s["pos"], s["neg_rand"]), auc(s["pos"], s["neg_deg"]))
            if out:
                log(f"  seed={seed} {lab}: " + " | ".join(f"{k} rand={v[0]:.3f} deg={v[1]:.3f}" for k, v in out.items())
                    + f" ({time.time() - t0:.0f}s)")
    log("all done")


if __name__ == "__main__":
    main()
