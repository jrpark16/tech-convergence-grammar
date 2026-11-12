"""
Domain overlap audit and target-purged pre-training networks.

1. Quantifies overlap among the eleven domain networks at the patent, node,
   edge and evaluation-pair level (output/results_r1/overlap_*.csv).
2. For every held-out domain D, rebuilds the other ten domain networks from
   patents that carry no CPC code with D's prefixes (patent-level purge), and
   writes their training edges (cutoff 2012) to
   output/graphs/purged_<D>/dom_<O>/train_edges.csv.

Edge semantics follow the original construction: a domain network contains
every patent bearing at least one code with the domain's prefixes, with an
edge between every pair of CPC main groups on such a patent.
"""

from __future__ import annotations

import os
from itertools import combinations

import numpy as np
import pandas as pd

from r1_common import (DOMAINS, GRAPHS, RES, CUT, load_cpc_base, domain_ids,
                       named_pairs, log)


def explode_pairs(cpc: pd.DataFrame, ids: set):
    """Long table of (patent index, year, group_a, group_b) over `ids`."""
    sub = cpc[cpc["appln_id"].isin(ids)]
    per_pat = sub.groupby(["appln_id", "year"])["group"].agg(
        lambda s: tuple(sorted(set(s))))
    pids, years, src, dst = [], [], [], []
    for k, ((pid, year), groups) in enumerate(per_pat.items()):
        if len(groups) < 2:
            continue
        for a, b in combinations(groups, 2):
            pids.append(pid); years.append(year); src.append(a); dst.append(b)
    df = pd.DataFrame({"appln_id": pids, "year": np.asarray(years, dtype=np.int16),
                       "src": src, "dst": dst})
    df["src"] = df["src"].astype("category")
    df["dst"] = df["dst"].astype("category")
    return df


def main():
    log("loading CPC base table")
    cpc = load_cpc_base()
    labs = list(DOMAINS)
    mem = {lab: domain_ids(cpc, DOMAINS[lab]) for lab in labs}
    for lab in labs:
        log(f"  {lab}: {len(mem[lab]):,} patents")

    # ---- patent-level overlap -------------------------------------------
    inter = pd.DataFrame(index=labs, columns=labs, dtype=float)
    jac = pd.DataFrame(index=labs, columns=labs, dtype=float)
    for a in labs:
        for b in labs:
            i = len(mem[a] & mem[b])
            inter.loc[a, b] = i
            jac.loc[a, b] = i / len(mem[a] | mem[b])
    inter.to_csv(f"{RES}/overlap_patents_intersection.csv", encoding="utf-8-sig")
    jac.to_csv(f"{RES}/overlap_patents_jaccard.csv", encoding="utf-8-sig")
    rows = []
    for a in labs:
        others = set().union(*[mem[b] for b in labs if b != a])
        shared = len(mem[a] & others)
        rows.append({"domain": a, "n_patents": len(mem[a]),
                     "n_shared_with_other_domains": shared,
                     "pct_shared": 100 * shared / len(mem[a])})
    pd.DataFrame(rows).to_csv(f"{RES}/overlap_patents_summary.csv",
                              index=False, encoding="utf-8-sig")
    log("patent-level overlap written")

    # ---- node / edge / evaluation-pair overlap ---------------------------
    tr, te, va, nodes = {}, {}, {}, {}
    for lab in labs:
        d = os.path.join(GRAPHS, f"dom_{lab}")
        tr[lab] = named_pairs(d, "train_edges")
        te[lab] = named_pairs(d, "split_test_pos")
        va[lab] = named_pairs(d, "split_val_pos")
        nodes[lab] = {x for p in tr[lab] for x in p}
    # pairs ever realised anywhere in the full network up to the cutoff
    full_tr = named_pairs(os.path.join(GRAPHS, "full_cpc_hist_v2"), "train_edges")

    # ---- purged networks --------------------------------------------------
    union_ids = set().union(*mem.values())
    log(f"exploding pairs for {len(union_ids):,} patents")
    pairs = explode_pairs(cpc, union_ids)
    log(f"  {len(pairs):,} patent-pair rows")
    pid_to_row = pairs["appln_id"]
    member = {lab: pid_to_row.isin(mem[lab]).values for lab in labs}

    summary, edge_rows = [], []
    for D in labs:
        not_d = ~member[D]
        purged_tr_union = set()
        for O in labs:
            if O == D:
                continue
            m = member[O] & not_d
            sub = pairs[m]
            train = (sub[sub["year"] <= CUT]
                     .groupby(["src", "dst"], observed=True).size()
                     .reset_index(name="weight"))
            out = os.path.join(GRAPHS, f"purged_{D}", f"dom_{O}")
            os.makedirs(out, exist_ok=True)
            train.to_csv(f"{out}/train_edges.csv", index=False, encoding="utf-8-sig")
            tp = set(zip(train["src"].astype(str), train["dst"].astype(str)))
            purged_tr_union |= tp
            summary.append({
                "held_out": D, "domain": O,
                "n_patents_original": len(mem[O]),
                "n_patents_purged": len(mem[O] - mem[D]),
                "n_train_edges_original": len(tr[O]),
                "n_train_edges_purged": len(tp)})
        others_tr = set().union(*[tr[o] for o in labs if o != D])
        others_nodes = set().union(*[nodes[o] for o in labs if o != D])
        edge_rows.append({
            "domain": D,
            "n_nodes": len(nodes[D]),
            "pct_nodes_in_other_networks": 100 * len(nodes[D] & others_nodes) / len(nodes[D]),
            "n_train_edges": len(tr[D]),
            "pct_train_edges_in_other_networks": 100 * len(tr[D] & others_tr) / len(tr[D]),
            "n_test_pos": len(te[D]),
            "pct_test_pos_in_other_networks": 100 * len(te[D] & others_tr) / len(te[D]),
            "pct_test_pos_in_purged_other_networks": 100 * len(te[D] & purged_tr_union) / len(te[D]),
            "pct_test_pos_realised_anywhere_by_cutoff": 100 * len(te[D] & full_tr) / len(te[D]),
            "n_val_pos": len(va[D]),
            "pct_val_pos_in_other_networks": 100 * len(va[D] & others_tr) / len(va[D]),
        })
        log(f"  purged networks for held-out {D} written")

    pd.DataFrame(summary).to_csv(f"{RES}/purged_network_sizes.csv",
                                 index=False, encoding="utf-8-sig")
    pd.DataFrame(edge_rows).to_csv(f"{RES}/overlap_edges_summary.csv",
                                   index=False, encoding="utf-8-sig")
    log("done")


if __name__ == "__main__":
    main()
