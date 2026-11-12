"""
Structure-only transfer under the target-purged design.

r1_lodo.py trains the structure-only held-out model on the ten networks as
built (LODO_STRUCT). This script adds the structure-only models that the
purged design and the boundary comparison need, on the same leave-one-
domain-out tasks and identical test pairs:

  LODO_PP2_STRUCT     structure only, degree-matched training negatives,
                      pre-trained on the ten other networks under the patent-
                      plus pair-level purge (the purged counterpart of
                      LODO_STRUCT; ablation of the main recipe)
  SPEC_STRUCT_T1      structure only, uniformly random training negatives,
                      in-domain specialist (the "structural recipe" used for
                      the era, resolution, office, science and control tests)
  LODO_PP2_STRUCT_T1  the structural recipe pre-trained on the ten other
                      networks under the patent- plus pair-level purge

Scores go to output/scores_r1/lodo/<D>_<model>_s<seed>.npz so that
r1_lodo_analysis.py includes them. The run is resumable.
"""

from __future__ import annotations

import os
import time

import numpy as np

from r1_common import DOMAINS, GRAPHS, SCORES, SEEDS, log, load_train_only, named_pairs  # adds src to sys.path
from transfer_v1 import load_domain
from semantic_v1 import train_condition, train_multi_condition
from r1_lodo import degmatch_negs, auc, append_row, score_pairs, EPOCHS, EPOCHS_MULTI

SDIR = os.path.join(SCORES, "lodo")


def main():
    labs = list(DOMAINS)
    doms = {lab: load_domain(GRAPHS, f"dom_{lab}") for lab in labs}
    tasks = {lab: {"pos": g["test_pos"], "neg_rand": g["test_neg"], "neg_deg": degmatch_negs(g)}
             for lab, g in doms.items()}
    purge_pairs = {lab: named_pairs(os.path.join(GRAPHS, f"dom_{lab}"), "split_val_pos")
                   | named_pairs(os.path.join(GRAPHS, f"dom_{lab}"), "split_test_pos") for lab in labs}

    def done(lab, model, seed):
        return os.path.exists(os.path.join(SDIR, f"{lab}_{model}_s{seed}.npz"))

    _purged = {}

    def purged(lab):
        if lab not in _purged:
            _purged[lab] = [load_train_only(os.path.join(GRAPHS, f"purged_{lab}", f"dom_{o}"), o,
                                            drop_pairs=purge_pairs[lab]) for o in labs if o != lab]
        return _purged[lab]

    for seed in SEEDS:
        t0 = time.time()
        for lab in labs:
            g, t = doms[lab], tasks[lab]
            specs = [("LODO_PP2_STRUCT", lambda: train_multi_condition(
                         purged(lab), "STRUCT", "T2", epochs=EPOCHS_MULTI, seed=seed, balanced=True)),
                     ("SPEC_STRUCT_T1", lambda: train_condition(g, "STRUCT", "T1", epochs=EPOCHS, seed=seed)),
                     ("LODO_PP2_STRUCT_T1", lambda: train_multi_condition(
                         purged(lab), "STRUCT", "T1", epochs=EPOCHS_MULTI, seed=seed, balanced=True))]
            for name, fn in specs:
                if done(lab, name, seed):
                    continue
                m = fn()
                s = {k: score_pairs(m, g, t[k]) for k in ("pos", "neg_rand", "neg_deg")}
                np.savez(os.path.join(SDIR, f"{lab}_{name}_s{seed}.npz"), **s)
                for reg in ("rand", "deg"):
                    append_row({"seed": seed, "domain": lab, "model": name, "regime": reg,
                                "auc": auc(s["pos"], s[f"neg_{reg}"])})
            log(f"  seed={seed} {lab} done ({time.time() - t0:.0f}s)")
    log("all done")


if __name__ == "__main__":
    main()
