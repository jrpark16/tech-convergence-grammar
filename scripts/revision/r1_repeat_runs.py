# -*- coding: utf-8 -*-
"""Run-to-run variation of the in-domain specialist (main recipe).

Training on a GPU is not bit-reproducible. This script retrains the specialist
of one or more domains twice for each of the five seeds and writes
results_r1/repeat_runs.csv (domain, seed, rep, auc_rand, auc_deg), so that the
variation between runs with the same seed can be set beside the variation
between seeds. Default domain: displays, the domain with the largest gap
between the transferred model and the specialist.
"""

import os
import sys

import pandas as pd

import r1_common as RC                                              # noqa: F401  (corrects the pair-feature cache)
from r1_common import GRAPHS, RES
from transfer_v1 import load_domain
from semantic_v1 import train_condition
from r1_lodo import degmatch_negs, auc, score_pairs


def main(labs):
    rows = []
    for lab in labs:
        for seed in (42, 43, 44, 45, 46):
            for rep in (1, 2):
                g = load_domain(GRAPHS, f"dom_{lab}")
                task = {"pos": g["test_pos"], "neg_rand": g["test_neg"], "neg_deg": degmatch_negs(g)}
                m = train_condition(g, "BOTH", "T2", epochs=300, seed=seed)
                s = {k: score_pairs(m, g, task[k]) for k in task}
                rows.append({"domain": lab, "seed": seed, "rep": rep,
                             "auc_rand": round(auc(s["pos"], s["neg_rand"]), 4),
                             "auc_deg": round(auc(s["pos"], s["neg_deg"]), 4)})
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "repeat_runs.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else ["displays"])
