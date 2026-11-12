"""
Prevalence of ICT classifications (CPC classes G06 and H04) in the eleven
domain networks: share of patents carrying at least one ICT code, share of
ICT nodes, share of training edges and of evaluation pairs with an ICT
endpoint. Output: output/results_r1/ict_prevalence.csv
"""

from __future__ import annotations

import os

import pandas as pd

from r1_common import (DOMAINS, GRAPHS, RES, ICT_PREFIXES, load_cpc_base,
                       domain_ids, named_pairs, log)

SUB = ("G06F", "G06N", "G06Q", "H04L", "H04W", "H04B", "H04N")


def main():
    cpc = load_cpc_base()
    cpc["ict"] = cpc["group"].str.startswith(ICT_PREFIXES)
    ict_ids = set(cpc.loc[cpc["ict"], "appln_id"])
    sub_ids = {s: set(cpc.loc[cpc["group"].str.startswith(s), "appln_id"]) for s in SUB}
    rows = []
    for lab, pref in DOMAINS.items():
        ids = domain_ids(cpc, pref)
        d = os.path.join(GRAPHS, f"dom_{lab}")
        tr = named_pairs(d, "train_edges")
        te = named_pairs(d, "split_test_pos")
        nodes = {x for p in tr for x in p}
        is_ict = lambda p: p[0].startswith(ICT_PREFIXES) or p[1].startswith(ICT_PREFIXES)
        row = {"domain": lab, "n_patents": len(ids),
               "pct_patents_with_ict_code": 100 * len(ids & ict_ids) / len(ids),
               "pct_nodes_ict": 100 * sum(n.startswith(ICT_PREFIXES) for n in nodes) / len(nodes),
               "pct_train_edges_ict_endpoint": 100 * sum(is_ict(p) for p in tr) / len(tr),
               "pct_test_pos_ict_endpoint": 100 * sum(is_ict(p) for p in te) / len(te)}
        for s in SUB:
            row[f"pct_patents_{s}"] = 100 * len(ids & sub_ids[s]) / len(ids)
        rows.append(row)
        log(f"  {lab}: {row['pct_patents_with_ict_code']:.1f}% patents with ICT code, "
            f"{row['pct_test_pos_ict_endpoint']:.1f}% test pairs with ICT endpoint")
    pd.DataFrame(rows).to_csv(os.path.join(RES, "ict_prevalence.csv"),
                              index=False, encoding="utf-8-sig")
    log("done")


if __name__ == "__main__":
    main()
