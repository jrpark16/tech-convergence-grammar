"""
Validation of the outcome operationalisation (first co-classification of two
CPC main groups with support of at least three patents).

On the full CPC network (1976-2023): pairs absent from the network up to the
2012 cutoff are grouped by the support they accumulate in 2013-2015
(1, 2, 3-4, 5-9, 10+ patents). For each group the script reports how many
pairs recur in 2016-2020 (at least one further patent), how many reach
cumulative support 10 by 2023, and the median number of patents 2016-2023.
A second table lists example test positives with CPC titles.
Outputs: output/results_r1/operationalisation_persistence.csv,
         output/results_r1/operationalisation_examples.csv
"""

from __future__ import annotations

import io
import os
import zipfile

import numpy as np
import pandas as pd

from r1_common import GRAPHS, RES, log

TITLES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "CPCTitleList.zip")


def load_titles() -> dict:
    out = {}
    if not os.path.exists(TITLES):
        return out
    with zipfile.ZipFile(TITLES) as z:
        for name in z.namelist():
            if not name.lower().endswith(".txt"):
                continue
            for line in io.TextIOWrapper(z.open(name), encoding="utf-8", errors="ignore"):
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3:
                    code, title = parts[0].strip(), parts[2].strip()
                    if code.endswith("/00"):
                        out[code[:-3]] = title
                    elif "/" not in code and code not in out:
                        out[code] = title
    return out


def main():
    edges = pd.read_csv(os.path.join(GRAPHS, "full_cpc_hist", "edges_yearly.csv"))
    train = edges[edges["year"] <= 2012].groupby(["src", "dst"])["weight"].sum()
    train_pairs = set(train.index)
    train_nodes = set(train.index.get_level_values(0)) | set(train.index.get_level_values(1))

    def support(y0, y1):
        f = edges[(edges["year"] >= y0) & (edges["year"] <= y1)].groupby(["src", "dst"])["weight"].sum()
        return f

    s_val = support(2013, 2015)
    s_val = s_val[~s_val.index.isin(train_pairs)]
    s_val = s_val[[a in train_nodes and b in train_nodes for a, b in s_val.index]]
    s_next = support(2016, 2020)
    s_all = support(2016, 2023)
    bins = pd.cut(s_val, [0, 1, 2, 4, 9, np.inf], labels=["1", "2", "3-4", "5-9", "10+"])
    rows = []
    for b in bins.cat.categories:
        idx = s_val.index[bins == b]
        nxt = s_next.reindex(idx).fillna(0)
        tot = s_all.reindex(idx).fillna(0)
        rows.append({"support_2013_2015": b, "n_pairs": len(idx),
                     "pct_recurring_2016_2020": 100 * (nxt > 0).mean(),
                     "pct_support_ge3_2016_2020": 100 * (nxt >= 3).mean(),
                     "pct_cumulative_ge10_by_2023": 100 * ((s_val.loc[idx] + tot) >= 10).mean(),
                     "median_patents_2016_2023": float(tot.median()),
                     "mean_patents_2016_2023": float(tot.mean())})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "operationalisation_persistence.csv"), index=False, encoding="utf-8-sig")
    print(out.round(1).to_string(index=False))

    titles = load_titles()
    test = pd.read_csv(os.path.join(GRAPHS, "full_cpc_hist_v2", "split_test_pos.csv"))
    rng = np.random.default_rng(42)
    ex = test.sample(min(20, len(test)), random_state=42).copy() if len(test) else test
    ex["title_src"] = ex["src"].map(titles).fillna("")
    ex["title_dst"] = ex["dst"].map(titles).fillna("")
    ex.to_csv(os.path.join(RES, "operationalisation_examples.csv"), index=False, encoding="utf-8-sig")
    log(f"titles loaded: {len(titles):,}; examples written")


if __name__ == "__main__":
    main()
