# -*- coding: utf-8 -*-
"""Structural properties of the patent-office networks of the exploratory jurisdictional test
(Section 3.5), computed as for the other transfer targets of Table S7, and the corrected row of the
science network (cutoff 2018).

The office networks were built by scripts/ntn_office_transfer.py from the non-terrestrial-network
patent families: cutoff 2018, validation 2019-2020, test 2021-2025, support of three.
Output: results_r1/network_properties_office.csv
"""
import os

import pandas as pd

from r1_common import GRAPHS, RES
from r1_controls import properties
from transfer_v1 import load_domain

CUT, VAL_UNTIL, TEST_UNTIL = 2018, 2020, 2025
OFFICES = ["US", "CN", "KR", "WO", "EP", "JP"]


def main():
    rows = []
    for off in OFFICES:
        label = f"ntn_{off}"
        g = load_domain(GRAPHS, label)
        edges = pd.read_csv(os.path.join(GRAPHS, label, "edges_yearly.csv"), encoding="utf-8-sig")
        row = properties(f"office:{off}", g, edges, CUT, VAL_UNTIL, TEST_UNTIL)
        row["first_year"] = int(edges["year"].min()); row["last_year"] = int(edges["year"].max())
        rows.append(row)
        print(row)
    # The science network is split at cutoff 2018 (scripts/openalex_transfer.py). r1_controls.py had
    # computed its recurrence on the years up to 2012 and labelled it with the windows of the patent
    # networks; the row written here replaces that one in Table S7.
    g = load_domain(GRAPHS, "openalex_concepts")
    edges = pd.read_csv(os.path.join(GRAPHS, "openalex_concepts", "edges_yearly.csv"), encoding="utf-8-sig")
    rows.append(properties("openalex_concepts", g, edges, 2018, 2020, 2023))
    print(rows[-1])
    # The folder of the full main-group network (full_cpc_v2, patents filed 2005-2012) holds no yearly edge
    # list, so r1_controls.py left its recurrence empty. Its training edges are the pairs of
    # full_cpc/edges_yearly.csv up to 2012 (asserted), from which the recurrence is computed; only this
    # field of its row in Table S7 is filled from here.
    e_full = pd.read_csv(os.path.join(GRAPHS, "full_cpc", "edges_yearly.csv"), encoding="utf-8-sig")
    tr = e_full[e_full["year"] <= 2012]
    per = tr.groupby(["src", "dst"])["year"].nunique()
    n_train = len(pd.read_csv(os.path.join(GRAPHS, "full_cpc_v2", "train_edges.csv")))
    assert len(per) == n_train, (len(per), n_train)
    rows.append({"network": "full_cpc_v2", "pct_train_pairs_recurring": 100 * float((per > 1).mean()),
                 "n_periods_train": int(tr["year"].nunique())})
    print(rows[-1])
    out = os.path.join(RES, "network_properties_office.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print("saved:", out)


if __name__ == "__main__":
    main()
