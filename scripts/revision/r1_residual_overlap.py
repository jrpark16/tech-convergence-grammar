# -*- coding: utf-8 -*-
"""Overlap that remains after the patent purge: the share of the held-out domain's own training
edges (class pairs linked on its patents up to the cutoff) that are still present in at least one
of the ten purged pre-training networks, where they are supported by patents outside the domain.

The pair purge removes only the held-out domain's validation and test positives from the other
networks, so the same share applies to the patent- and pair-purged design.
Reads output/graphs/dom_<D>/train_edges.csv and output/graphs/purged_<D>/dom_<O>/train_edges.csv
(written by r1_build_purged.py). Output: results_r1/overlap_edges_after_purge.csv
"""
import os

import pandas as pd

from r1_common import DOMAINS, GRAPHS, RES


def pairs(path):
    e = pd.read_csv(path, encoding="utf-8-sig", usecols=["src", "dst"], dtype=str)
    return {tuple(sorted(p)) for p in zip(e["src"], e["dst"])}


def main():
    labs = list(DOMAINS)
    rows = []
    for D in labs:
        own = pairs(os.path.join(GRAPHS, f"dom_{D}", "train_edges.csv"))
        before, after = set(), set()
        for O in labs:
            if O == D:
                continue
            before |= pairs(os.path.join(GRAPHS, f"dom_{O}", "train_edges.csv"))
            after |= pairs(os.path.join(GRAPHS, f"purged_{D}", f"dom_{O}", "train_edges.csv"))
        rows.append({"domain": D, "n_train_edges": len(own),
                     "pct_train_edges_in_other_networks": 100 * len(own & before) / len(own),
                     "pct_train_edges_in_purged_other_networks": 100 * len(own & after) / len(own)})
        print(rows[-1])
    out = os.path.join(RES, "overlap_edges_after_purge.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print("saved:", out)


if __name__ == "__main__":
    main()
