"""Build the full-CPC main-group co-classification network and rollback split from USPTO PatentsView raw tables."""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from graph_build_v1 import rollback_split, top_emerging  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data", "raw")
OUT_DIR = os.path.join(ROOT, "output", "graphs", "full_cpc")

YEAR_MIN, YEAR_MAX = 1976, 2023
CUT, VAL_UNTIL, MIN_SUPPORT = 2015, 2018, 3
MAX_GROUPS_PER_PATENT = 20
TARGET_EXCLUSION = ("G06N10", "H10N60", "B82Y10")


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _clean_id(s: pd.Series) -> pd.Series:
    """IF  _clean :  +  '.0' ."""
    return s.astype("string").str.strip().str.replace(
        r"\.0$", "", regex=True)


def load_year_map() -> pd.Series:
    pat = pd.read_csv(
        os.path.join(DATA_DIR, "patents.csv"),
        usecols=["appln_id", "filing_year"],
        dtype={"appln_id": "string", "filing_year": "float64"})
    pat = pat.dropna()
    pat["appln_id"] = _clean_id(pat["appln_id"])
    pat["filing_year"] = pat["filing_year"].astype("int32")
    pat = pat[(pat["filing_year"] >= YEAR_MIN)
              & (pat["filing_year"] <= YEAR_MAX)]
    log(f"patents in [{YEAR_MIN},{YEAR_MAX}]: {len(pat):,}")
    return pat.set_index("appln_id")["filing_year"]


def load_cpc(cpc_path: str | None = None) -> pd.DataFrame:
    cpc = pd.read_csv(
        cpc_path or os.path.join(DATA_DIR, "cpc.csv"),
        dtype={"appln_id": "string", "cpc_code": "string"}).dropna()
    cpc["appln_id"] = _clean_id(cpc["appln_id"])
    cpc["cpc_code"] = cpc["cpc_code"].str.replace(" ", "", regex=False)
    log(f"cpc rows: {len(cpc):,}")

    bad = cpc.loc[cpc["cpc_code"].str.startswith(TARGET_EXCLUSION),
                  "appln_id"].unique()
    cpc = cpc[~cpc["appln_id"].isin(set(bad))]
    log(f"leakage guard: excluded quantum-target patents: {len(bad):,} excluded")

    cpc["group"] = cpc["cpc_code"].str.split("/").str[0]
    return cpc[["appln_id", "group"]]


def main(cpc_path: str | None = None, out_dir: str | None = None):
    global OUT_DIR
    if out_dir:
        OUT_DIR = out_dir
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()

    ymap = load_year_map()
    cpc = load_cpc(cpc_path)

    cpc = cpc.drop_duplicates()
    cpc["year"] = cpc["appln_id"].map(ymap)
    cpc = cpc.dropna(subset=["year"])
    cpc["year"] = cpc["year"].astype("int32")

    sizes = cpc.groupby("appln_id")["group"].size()
    n_before = sizes.shape[0]
    keep = sizes[sizes <= MAX_GROUPS_PER_PATENT].index
    n_capped = n_before - len(keep)
    cpc = cpc[cpc["appln_id"].isin(keep)]
    log(f"code cap {MAX_GROUPS_PER_PATENT} over-cap excluded: {n_capped:,} "
        f"({n_capped / n_before:.3%})")

    cpc["gid"] = cpc["group"].astype("category")
    cats = cpc["gid"].cat.categories
    cpc["gid"] = cpc["gid"].cat.codes.astype("int32")
    cpc["pid"] = pd.factorize(cpc["appln_id"])[0].astype("int64")

    frames = []
    for year, sub in cpc.groupby("year", sort=True):
        s = sub[["pid", "gid"]]
        m = s.merge(s, on="pid")
        m = m[m["gid_x"] < m["gid_y"]]
        e = (m.groupby(["gid_x", "gid_y"], sort=False)
             .size().reset_index(name="weight"))
        e.insert(0, "year", year)
        frames.append(e)
    edges = pd.concat(frames, ignore_index=True)
    edges["src"] = cats[edges["gid_x"]]
    edges["dst"] = cats[edges["gid_y"]]
    edges = edges[["year", "src", "dst", "weight"]].sort_values(
        ["year", "weight"], ascending=[True, False])
    log(f"yearly edge records: {len(edges):,}")

    nodes = pd.DataFrame(
        {"node": sorted(set(edges["src"]) | set(edges["dst"]))})
    nodes["node_id"] = range(len(nodes))
    nodes.to_csv(f"{OUT_DIR}/nodes.csv", index=False, encoding="utf-8-sig")
    edges.to_csv(f"{OUT_DIR}/edges_yearly.csv", index=False,
                 encoding="utf-8-sig")

    split_stats = rollback_split(
        edges, label="full_cpc",
        out_root=os.path.join(ROOT, "output", "graphs"),
        cut=CUT, val_until=VAL_UNTIL, min_support=MIN_SUPPORT)
    log(f"split: {split_stats}")

    emerging = top_emerging(edges, cut=CUT, top=20)

    n, e_uniq = len(nodes), edges.groupby(["src", "dst"]).size().shape[0]
    summary = {
        "year_range": [YEAR_MIN, YEAR_MAX],
        "cut": CUT, "val_until": VAL_UNTIL, "min_support": MIN_SUPPORT,
        "max_groups_per_patent": MAX_GROUPS_PER_PATENT,
        "target_exclusion": list(TARGET_EXCLUSION),
        "n_patents": int(cpc["appln_id"].nunique()),
        "n_patents_capped_out": int(n_capped),
        "n_nodes": n,
        "n_unique_edges": int(e_uniq),
        "density": round(2 * e_uniq / (n * (n - 1)), 6),
        **{k: int(v) for k, v in split_stats.items() if k != "label"},
        "top_emerging_post_cut": emerging.to_dict("records"),
        "runtime_sec": round(time.time() - t0, 1),
    }
    with open(f"{OUT_DIR}/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log(f"done in {summary['runtime_sec']}s → {OUT_DIR}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpc-file", default=None,
                    help=" CPC CSV  (: IF data/raw/cpc.csv)")
    ap.add_argument("--out-name", default=None,
                    help="   (: full_cpc)")
    a = ap.parse_args()
    out = (os.path.join(ROOT, "output", "graphs", a.out_name)
           if a.out_name else None)
    main(cpc_path=a.cpc_file, out_dir=out)
