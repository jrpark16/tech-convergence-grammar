"""
Effect of the pair-feature cache correction (see r1_common.py).

semantic_pair_features() of the model code stores the co-occurrence
(PPMI-SVD) vectors of a graph in g["_sem"]. Training works on a shallow copy
of the graph whose adjacency is the message-passing adjacency A_mp (85% of
the training edges). When the graph object has been scored before, the copy
inherits vectors computed from the FULL training adjacency, which contains
the 15% of edges held out as supervision positives, so the
context-similarity feature of the training positives is inflated.

For every domain and two seeds this script trains the main-recipe specialist
twice with the same seed on a graph object whose cache is filled:
  corrected  vectors recomputed from A_mp (the function used by all r1_* scripts)
  original   vectors inherited from the full adjacency (the uncorrected function)
and reports the test AUC of both and the mean context-similarity rank of the
training positives under the two sets of vectors.
Output: output/results_r1/cache_check.csv
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

import r1_common as RC
from r1_common import DOMAINS, GRAPHS, RES, log                     # adds src to sys.path
import semantic_v1
from transfer_v1 import load_domain
from semantic_v1 import train_condition, _mp_split
from r1_lodo import degmatch_negs, auc, score_pairs


def main():
    rows = []
    for lab in DOMAINS:
        for seed in (42, 43):
            g = load_domain(GRAPHS, f"dom_{lab}")
            task = {"pos": g["test_pos"], "neg_rand": g["test_neg"], "neg_deg": degmatch_negs(g)}
            RC.semantic_pair_features(g, task["pos"][:2])           # fill the cache from the full adjacency
            res = {}
            for name, fn in (("corrected", RC.semantic_pair_features), ("original", RC._spf_original)):
                semantic_v1.semantic_pair_features = fn
                m = train_condition(g, "BOTH", "T2", epochs=300, seed=seed)
                semantic_v1.semantic_pair_features = RC.semantic_pair_features
                s = {k: score_pairs(m, g, task[k]) for k in task}
                res[name] = (auc(s["pos"], s["neg_rand"]), auc(s["pos"], s["neg_deg"]))
            A_mp, pos, _ = _mp_split(g, 0.15, seed)
            f_corr = RC.semantic_pair_features({**g, "A": A_mp}, pos)[:, 3].mean()
            f_orig = RC._spf_original({**g, "A": A_mp}, pos)[:, 3].mean()
            rows.append({"domain": lab, "seed": seed,
                         "auc_rand_corrected": res["corrected"][0], "auc_rand_original": res["original"][0],
                         "auc_deg_corrected": res["corrected"][1], "auc_deg_original": res["original"][1],
                         "cos_rank_train_pos_corrected": f_corr, "cos_rank_train_pos_original": f_orig})
            log(f"{lab} seed={seed}: rand corrected {res['corrected'][0]:.3f} original {res['original'][0]:.3f} | "
                f"deg corrected {res['corrected'][1]:.3f} original {res['original'][1]:.3f} | cos-rank of training "
                f"positives corrected {f_corr:.3f} original {f_orig:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "cache_check.csv"), index=False, encoding="utf-8-sig")
    print(df.drop(columns=["domain", "seed"]).mean(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main()
