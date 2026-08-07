"""Build auxiliary networks and splits: full-CPC v2 split, era cuts, subclass-level network, and the eleven domain splits."""

from __future__ import annotations

import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from transfer_v1 import rollback_split_v2  # noqa: E402
from build_full_cpc_graph import (  # noqa: E402
    DATA_DIR, TARGET_EXCLUSION, YEAR_MIN, YEAR_MAX,
    MAX_GROUPS_PER_PATENT, _clean_id, load_year_map)

OUT_ROOT = os.path.join(ROOT, "output", "graphs")
FULL_EDGES = os.path.join(OUT_ROOT, "full_cpc", "edges_yearly.csv")
ERA_CUTS = (1985, 1995, 2005)


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_subclass_edges() -> pd.DataFrame:
    """ CPC     (full   )."""
    ymap = load_year_map()
    cpc = pd.read_csv(
        os.path.join(DATA_DIR, "cpc.csv"),
        dtype={"appln_id": "string", "cpc_code": "string"}).dropna()
    cpc["appln_id"] = _clean_id(cpc["appln_id"])
    cpc["cpc_code"] = cpc["cpc_code"].str.replace(" ", "", regex=False)
    bad = cpc.loc[cpc["cpc_code"].str.startswith(TARGET_EXCLUSION),
                  "appln_id"].unique()
    cpc = cpc[~cpc["appln_id"].isin(set(bad))]
    cpc["group"] = cpc["cpc_code"].str[:4]
    cpc = cpc[["appln_id", "group"]].drop_duplicates()
    cpc["year"] = cpc["appln_id"].map(ymap)
    cpc = cpc.dropna(subset=["year"])
    cpc["year"] = cpc["year"].astype("int32")

    sizes = cpc.groupby("appln_id")["group"].size()
    keep = sizes[sizes <= MAX_GROUPS_PER_PATENT].index
    cpc = cpc[cpc["appln_id"].isin(keep)]

    cpc["gid"] = cpc["group"].astype("category")
    cats = cpc["gid"].cat.categories
    cpc["gid"] = cpc["gid"].cat.codes.astype("int32")
    cpc["pid"] = pd.factorize(cpc["appln_id"])[0]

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
    return edges[["year", "src", "dst", "weight"]]


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)

    log("loading full main-group edges")
    full = pd.read_csv(FULL_EDGES)

    log("full_cpc_v2 split (cut 2012)")
    print(rollback_split_v2(full, "full_cpc_v2", OUT_ROOT,
                            cut=2012, val_until=2015, test_until=2018))

    for c in ERA_CUTS:
        log(f"era cut {c} split")
        print(rollback_split_v2(full, f"full_cpc_cut{c}", OUT_ROOT,
                                cut=c, val_until=c + 3, test_until=c + 6))

    log("building subclass graph")
    sub_edges = build_subclass_edges()
    d = os.path.join(OUT_ROOT, "full_subclass_v2")
    os.makedirs(d, exist_ok=True)
    sub_edges.sort_values(["year", "weight"], ascending=[True, False]).to_csv(
        f"{d}/edges_yearly.csv", index=False, encoding="utf-8-sig")
    print(rollback_split_v2(sub_edges, "full_subclass_v2", OUT_ROOT,
                            cut=2012, val_until=2015, test_until=2018))

    log("11  v2 split ")
    domains = [x for x in os.listdir(os.path.join(ROOT, "output", "graphs"))
               if os.path.isdir(os.path.join(ROOT, "output", "graphs", x))]
    for lab in sorted(domains):
        e = pd.read_csv(os.path.join(
            ROOT, "output", "graphs", lab, "edges_yearly.csv"))
        print(rollback_split_v2(e, f"dom_{lab}", OUT_ROOT,
                                cut=2012, val_until=2015, test_until=2018))
    log("done")


if __name__ == "__main__":
    main()
