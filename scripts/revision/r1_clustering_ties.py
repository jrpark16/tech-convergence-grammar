# -*- coding: utf-8 -*-
"""Share of nodes whose local clustering coefficient is exactly zero in every transfer target and in
the network on which the boundary-test model is pre-trained. The clustering coefficient enters the
model as a within-graph rank, so nodes tied at zero carry no information through that feature.
Output: results_r1/clustering_ties.csv
"""
import os

import networkx as nx
import numpy as np
import pandas as pd

from r1_common import DOMAINS, GRAPHS, RES
from transfer_v1 import load_domain

TARGETS = ([(f"patent:{d}", f"dom_{d}") for d in DOMAINS]
           + [("full_cpc_v2", "full_cpc_v2"), ("full_subclass_v2", "full_subclass_v2"),
              ("openalex_concepts", "openalex_concepts")]
           + [(f"office:{o}", f"ntn_{o}") for o in ("US", "CN", "KR", "WO")]
           + [(f"control:{c}", f"ctrl_{c}") for c in ("collegemsg", "mathoverflow", "email_eu", "askubuntu",
                                                         "superuser")])


def main():
    rows = []
    for name, lab in TARGETS:
        g = load_domain(GRAPHS, lab)
        G = nx.from_scipy_sparse_array(g["A"].tocsr())
        c = np.array(list(nx.clustering(G).values()))
        rows.append({"network": name, "n_nodes": len(c), "avg_clustering": float(c.mean()),
                     "pct_nodes_clustering_zero": 100 * float((c == 0).mean())})
        print(rows[-1])
    out = os.path.join(RES, "clustering_ties.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print("saved:", out)


if __name__ == "__main__":
    main()
