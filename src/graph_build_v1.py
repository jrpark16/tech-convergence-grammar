"""Domain-level co-classification graph construction and rollback splitting utilities."""

from __future__ import annotations

import os
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd


def _clean(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def load_base(data_dir: str, exclusion_prefixes: list[str] | None,
              year_min: int, year_max: int):
    """-, -  preparing (  )."""
    pat = pd.read_csv(f"{data_dir}/patents.csv",
                      dtype={"appln_id": str, "applicant_id": str})
    pat["appln_id"] = _clean(pat["appln_id"])
    pat["filing_year"] = pd.to_numeric(pat["filing_year"], errors="coerce")
    pat = pat.dropna(subset=["filing_year"])
    pat["filing_year"] = pat["filing_year"].astype(int)
    ymap = pat.set_index("appln_id")["filing_year"]

    cpc = pd.read_csv(f"{data_dir}/cpc.csv", dtype=str).dropna()
    cpc["appln_id"] = _clean(cpc["appln_id"])
    cpc["cpc_code"] = cpc["cpc_code"].str.replace(" ", "", regex=False)

    if exclusion_prefixes:
        bad = set(cpc.loc[cpc["cpc_code"].str.startswith(
            tuple(exclusion_prefixes)), "appln_id"])
        cpc = cpc[~cpc["appln_id"].isin(bad)]
        print(f"· leakage guard: excluded target patents: {len(bad):,} excluded")

    cpc["group"] = cpc["cpc_code"].str.split("/").str[0]
    cpc["subclass"] = cpc["cpc_code"].str[:4]
    cpc["year"] = cpc["appln_id"].map(ymap)
    cpc = cpc.dropna(subset=["year"])
    cpc = cpc[(cpc["year"] >= year_min) & (cpc["year"] <= year_max)]
    cpc["year"] = cpc["year"].astype(int)
    return cpc


def build_domain_graph(cpc: pd.DataFrame, label: str, prefixes: tuple,
                       out_root: str) -> dict:
    """     ."""
    dom_ids = set(cpc.loc[cpc["subclass"].str.startswith(prefixes), "appln_id"])
    sub = cpc[cpc["appln_id"].isin(dom_ids)]
    per_pat = sub.groupby(["appln_id", "year"])["group"].agg(
        lambda s: tuple(sorted(set(s))))

    counter: Counter = Counter()
    for (pid, year), groups in per_pat.items():
        for a, b in combinations(groups, 2):
            counter[(year, a, b)] += 1

    edges = pd.DataFrame(
        [(y, a, b, w) for (y, a, b), w in counter.items()],
        columns=["year", "src", "dst", "weight"]).sort_values(
        ["year", "weight"], ascending=[True, False])
    nodes = pd.DataFrame({"node": sorted(
        set(edges["src"]) | set(edges["dst"]))})
    nodes["node_id"] = range(len(nodes))

    d = os.path.join(out_root, label)
    os.makedirs(d, exist_ok=True)
    nodes.to_csv(f"{d}/nodes.csv", index=False, encoding="utf-8-sig")
    edges.to_csv(f"{d}/edges_yearly.csv", index=False, encoding="utf-8-sig")

    n, e = len(nodes), edges.groupby(["src", "dst"]).size().shape[0]
    return {"label": label, "n_patents": len(dom_ids), "n_nodes": n,
            "n_unique_edges": e,
            "density": round(2 * e / (n * (n - 1)), 5) if n > 1 else np.nan,
            "edges": edges, "nodes": nodes}


def rollback_split(edges: pd.DataFrame, label: str, out_root: str,
                   cut: int = 2015, val_until: int = 2018,
                   min_support: int = 3, neg_ratio: int = 1,
                   seed: int = 42) -> dict:
    """  split +   ."""
    rng = np.random.default_rng(seed)
    d = os.path.join(out_root, label)

    train = (edges[edges["year"] <= cut]
             .groupby(["src", "dst"], as_index=False)["weight"].sum())
    train_pairs = set(map(tuple, train[["src", "dst"]].values))

    def _new_pairs(y0, y1):
        fut = (edges[(edges["year"] >= y0) & (edges["year"] <= y1)]
               .groupby(["src", "dst"], as_index=False)["weight"].sum())
        fut = fut[fut["weight"] >= min_support]
        if fut.empty:
            return pd.DataFrame(columns=["src", "dst", "weight"])
        pairs = pd.Series(list(zip(fut["src"], fut["dst"])), index=fut.index)
        return fut[~pairs.isin(train_pairs)]

    val_pos = _new_pairs(cut + 1, val_until)
    test_pos = _new_pairs(val_until + 1, int(edges["year"].max()))

    nodes = sorted(set(edges["src"]) | set(edges["dst"]))
    all_known = train_pairs \
        | set(map(tuple, val_pos[["src", "dst"]].values)) \
        | set(map(tuple, test_pos[["src", "dst"]].values))

    def _neg(k):
        out, guard = set(), 0
        while len(out) < k and guard < k * 50:
            a, b = rng.choice(nodes, 2, replace=False)
            p = (a, b) if a < b else (b, a)
            if p not in all_known:
                out.add(p)
            guard += 1
        return pd.DataFrame(sorted(out), columns=["src", "dst"])

    val_neg = _neg(len(val_pos) * neg_ratio)
    test_neg = _neg(len(test_pos) * neg_ratio)

    train.to_csv(f"{d}/train_edges.csv", index=False, encoding="utf-8-sig")
    val_pos.to_csv(f"{d}/split_val_pos.csv", index=False, encoding="utf-8-sig")
    val_neg.to_csv(f"{d}/split_val_neg.csv", index=False, encoding="utf-8-sig")
    test_pos.to_csv(f"{d}/split_test_pos.csv", index=False, encoding="utf-8-sig")
    test_neg.to_csv(f"{d}/split_test_neg.csv", index=False, encoding="utf-8-sig")

    leak = (set(map(tuple, val_pos[["src", "dst"]].values)) |
            set(map(tuple, test_pos[["src", "dst"]].values))) & train_pairs
    assert not leak, f"{label}: split leakage {len(leak)}!"

    return {"label": label, "train_edges": len(train),
            "val_pos": len(val_pos), "test_pos": len(test_pos),
            "val_neg": len(val_neg), "test_neg": len(test_neg)}


def top_emerging(edges: pd.DataFrame, cut: int = 2015,
                 top: int = 5) -> pd.DataFrame:
    """        —  ."""
    train_pairs = set(map(tuple, edges[edges["year"] <= cut]
                          [["src", "dst"]].drop_duplicates().values))
    fut = (edges[edges["year"] > cut]
           .groupby(["src", "dst"], as_index=False)["weight"].sum())
    if fut.empty:
        return pd.DataFrame(columns=["src", "dst", "weight"])
    pairs = pd.Series(list(zip(fut["src"], fut["dst"])), index=fut.index)
    fut = fut[~pairs.isin(train_pairs)]
    return fut.nlargest(top, "weight")
