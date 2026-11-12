"""
Robustness of transfer to a broad definition of ICT.

r1_lodo.py removes the classes G06 and H04 from pre-training (LODO_NOICT).
ICT in a broad sense also covers information storage, basic electronic
circuitry, audio-visual technology, ICT for specific application fields and
semiconductors. This script uses the electrical-engineering fields 3 to 8
of the WIPO technology concordance (Schmoch, 2008), at CPC class or
subclass level:

  G06, G16, G11, G10L, G09, G08C, H03, H04, H05K, H01P, H01Q, H01L

  LODO_NOICT2  the main recipe pre-trained on the patent-purged networks of
               the other ten domains with every node in these classes, and
               its edges, removed

It also writes the prevalence of broad-ICT codes per domain
(output/results_r1/ict_broad_prevalence.csv). Scores go to
output/scores_r1/lodo/<D>_LODO_NOICT2_s<seed>.npz. Resumable.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from r1_common import DOMAINS, GRAPHS, RES, SCORES, SEEDS, log, load_train_only, named_pairs, load_cpc_base, domain_ids
from transfer_v1 import load_domain
from semantic_v1 import train_multi_condition
from r1_lodo import degmatch_negs, auc, score_pairs, EPOCHS_MULTI

ICT_BROAD = ("G06", "G16", "G11", "G10L", "G09", "G08C", "H03", "H04", "H05K", "H01P", "H01Q", "H01L")
SDIR = os.path.join(SCORES, "lodo")


def prevalence():
    out = os.path.join(RES, "ict_broad_prevalence.csv")
    if os.path.exists(out):
        return
    cpc = load_cpc_base()
    ict_ids = set(cpc.loc[cpc["group"].str.startswith(ICT_BROAD), "appln_id"])
    rows = []
    for lab, pref in DOMAINS.items():
        ids = domain_ids(cpc, pref)
        d = os.path.join(GRAPHS, f"dom_{lab}")
        tr = named_pairs(d, "train_edges"); te = named_pairs(d, "split_test_pos")
        nodes = {x for p in tr for x in p}
        is_ict = lambda p: p[0].startswith(ICT_BROAD) or p[1].startswith(ICT_BROAD)
        rows.append({"domain": lab, "n_patents": len(ids),
                     "pct_patents_with_broad_ict_code": 100 * len(ids & ict_ids) / len(ids),
                     "pct_nodes_broad_ict": 100 * sum(n.startswith(ICT_BROAD) for n in nodes) / len(nodes),
                     "pct_train_edges_broad_ict_endpoint": 100 * sum(is_ict(p) for p in tr) / len(tr),
                     "pct_test_pos_broad_ict_endpoint": 100 * sum(is_ict(p) for p in te) / len(te)})
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    log("broad-ICT prevalence written")


def main():
    labs = list(DOMAINS)
    doms = {lab: load_domain(GRAPHS, f"dom_{lab}") for lab in labs}
    tasks = {lab: {"pos": g["test_pos"], "neg_rand": g["test_neg"], "neg_deg": degmatch_negs(g)}
             for lab, g in doms.items()}
    sizes = []
    for seed in SEEDS:
        t0 = time.time()
        for lab in labs:
            p = os.path.join(SDIR, f"{lab}_LODO_NOICT2_s{seed}.npz")
            if os.path.exists(p):
                continue
            graphs = [load_train_only(os.path.join(GRAPHS, f"purged_{lab}", f"dom_{o}"), o,
                                      drop_node_prefixes=ICT_BROAD) for o in labs if o != lab]
            if seed == SEEDS[0]:
                sizes.append({"held_out": lab, "n_graphs": len(graphs),
                              "min_edges": min(int(x["A"].nnz // 2) for x in graphs),
                              "total_edges": sum(int(x["A"].nnz // 2) for x in graphs)})
            m = train_multi_condition(graphs, "BOTH", "T2", epochs=EPOCHS_MULTI, seed=seed, balanced=True)
            g, t = doms[lab], tasks[lab]
            s = {k: score_pairs(m, g, t[k]) for k in ("pos", "neg_rand", "neg_deg")}
            np.savez(p, **s)
            log(f"  seed={seed} {lab}: rand={auc(s['pos'], s['neg_rand']):.3f} deg={auc(s['pos'], s['neg_deg']):.3f} "
                f"({time.time() - t0:.0f}s)")
    if sizes:
        pd.DataFrame(sizes).to_csv(os.path.join(RES, "ict_broad_network_sizes.csv"), index=False, encoding="utf-8-sig")
    prevalence()
    log("all done")


if __name__ == "__main__":
    main()
