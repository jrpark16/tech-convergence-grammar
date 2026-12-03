"""
Extended non-knowledge control set and structural property table.

Applies the patent-trained structural model zero-shot to additional public
temporal interaction networks (SNAP) under the same rollback protocol as the
original controls, and tabulates basic structural properties of every
transfer target (patent domains, science, controls) so that the transfer
gap can be read against network size, density, clustering and recurrence.

Datasets are read from data/control/; files that are absent are skipped
(no download is attempted here).

Outputs: output/results_r1/controls_r1.csv, controls_r1_raw.csv,
         network_properties.csv
"""

from __future__ import annotations

import gzip
import os
import time

import networkx as nx
import numpy as np
import pandas as pd

from r1_common import DOMAINS, GRAPHS, RES, ROOT, SEEDS, log
from transfer_v1 import (rollback_split_v2, load_domain, train_domain, evaluate,
                         heuristic_baselines)

DATA = os.path.join(ROOT, "data", "control")
EPOCHS = 300

SETS = {
    "collegemsg": {"file": "CollegeMsg.txt.gz", "sep": " ", "cols": (0, 1, 2), "bins": 13,
                   "cut": 8, "val_until": 10, "test_until": 13},
    "bitcoinotc": {"file": "soc-sign-bitcoinotc.csv.gz", "sep": ",", "cols": (0, 1, 3), "bins": None,
                   "cut": 2013, "val_until": 2014, "test_until": 2016},
    "mathoverflow": {"file": "sx-mathoverflow.txt.gz", "sep": " ", "cols": (0, 1, 2), "bins": None,
                     "cut": 2013, "val_until": 2014, "test_until": 2016},
    # the e-mail network saturates within its first months, so the cutoff is placed at
    # one quarter of the span (52 equal periods) to leave enough first-time pairs for testing
    "email_eu": {"file": "email-Eu-core-temporal.txt.gz", "sep": " ", "cols": (0, 1, 2), "bins": 52,
                 "cut": 13, "val_until": 26, "test_until": 52},
    "askubuntu": {"file": "sx-askubuntu.txt.gz", "sep": " ", "cols": (0, 1, 2), "bins": None,
                  "cut": 2013, "val_until": 2014, "test_until": 2016},
    "superuser": {"file": "sx-superuser.txt.gz", "sep": " ", "cols": (0, 1, 2), "bins": None,
                  "cut": 2013, "val_until": 2014, "test_until": 2016},
}


def build_edges(cfg: dict) -> pd.DataFrame | None:
    path = os.path.join(DATA, cfg["file"])
    if not os.path.exists(path):
        return None
    with gzip.open(path, "rt") as fh:
        df = pd.read_csv(fh, sep=cfg["sep"], header=None, usecols=list(cfg["cols"]),
                         names=["u", "v", "t"])
    df = df.dropna()
    df = df[df["u"] != df["v"]]
    if cfg["bins"]:
        t0, t1 = df["t"].min(), df["t"].max()
        df["year"] = np.minimum(((df["t"] - t0) / (t1 - t0 + 1) * cfg["bins"]).astype(int) + 1, cfg["bins"])
    else:
        df["year"] = pd.to_datetime(df["t"], unit="s").dt.year
    a, b = np.minimum(df["u"], df["v"]), np.maximum(df["u"], df["v"])
    return (pd.DataFrame({"year": df["year"], "src": a, "dst": b})
            .groupby(["year", "src", "dst"]).size().reset_index(name="weight"))


def properties(label: str, g: dict, edges: pd.DataFrame | None, cut, val_until=None, test_until=None) -> dict:
    A = g["A"].tocsr()
    n = g["n"]; m = int(A.sum() // 2)
    G = nx.from_scipy_sparse_array(A)
    deg = np.asarray(A.sum(1)).ravel()
    row = {"network": label, "cutoff": cut, "val_until": val_until, "test_until": test_until,
           "n_nodes": n, "n_train_edges": m,
           "density": 2 * m / (n * (n - 1)) if n > 1 else np.nan,
           "mean_degree": float(deg.mean()), "median_degree": float(np.median(deg)),
           "avg_clustering": nx.average_clustering(G),
           "n_val_pos": len(g["val_pos"]), "n_test_pos": len(g["test_pos"])}
    if edges is not None:
        tr = edges[edges["year"] <= cut]
        per = tr.groupby(["src", "dst"])["year"].nunique()
        row["pct_train_pairs_recurring"] = 100 * float((per > 1).mean())
        row["n_periods_train"] = int(tr["year"].nunique())
    return row


def main():
    props = []
    for lab in DOMAINS:
        g = load_domain(GRAPHS, f"dom_{lab}")
        e = pd.read_csv(os.path.join(GRAPHS, lab, "edges_yearly.csv"))
        props.append(properties(f"patent:{lab}", g, e, 2012, 2015, 2018))
    # cutoff, end of validation, end of test: the science network is split at 2018 (openalex_transfer.py)
    for lab, win in (("full_cpc_v2", (2012, 2015, 2018)), ("full_subclass_v2", (2012, 2015, 2018)),
                     ("openalex_concepts", (2018, 2020, 2023))):
        d = os.path.join(GRAPHS, lab)
        if os.path.isdir(d):
            g = load_domain(GRAPHS, lab)
            ep = os.path.join(d, "edges_yearly.csv")
            e = pd.read_csv(ep) if os.path.exists(ep) else None
            props.append(properties(lab, g, e, *win))

    graphs, cfgs = {}, {}
    for name, cfg in SETS.items():
        e = build_edges(cfg)
        if e is None:
            log(f"{name}: file missing, skipped")
            continue
        lab = f"ctrl_{name}"
        d = os.path.join(GRAPHS, lab)
        os.makedirs(d, exist_ok=True)
        e.to_csv(f"{d}/edges_yearly.csv", index=False, encoding="utf-8-sig")
        s = rollback_split_v2(e, lab, GRAPHS, cut=cfg["cut"], val_until=cfg["val_until"],
                              test_until=cfg["test_until"])
        log(f"  {name}: {s}")
        graphs[name] = load_domain(GRAPHS, lab)
        cfgs[name] = cfg
        props.append(properties(f"control:{name}", graphs[name], e, cfg["cut"], cfg["val_until"], cfg["test_until"]))
    pd.DataFrame(props).to_csv(os.path.join(RES, "network_properties.csv"), index=False, encoding="utf-8-sig")

    g_full = load_domain(GRAPHS, "full_cpc_v2")
    rows = []
    for seed in SEEDS:
        t0 = time.time()
        m = train_domain(g_full, epochs=EPOCHS, seed=seed)
        log(f"patent model seed={seed} ({time.time() - t0:.0f}s)")
        for name, g in graphs.items():
            if len(g["test_pos"]) < 30:
                log(f"  {name}: test_pos={len(g['test_pos'])} - skipped")
                continue
            zs = evaluate(m, g, "test")
            sp = evaluate(train_domain(g, epochs=EPOCHS, seed=seed), g, "test")
            h = heuristic_baselines(g, "test") if seed == SEEDS[0] else {}
            rows.append({"seed": seed, "network": name, "n_test_pos": len(g["test_pos"]),
                         "zero_shot_AUC": zs["auc"], "specialist_AUC": sp["auc"],
                         "transfer_ratio": zs["auc"] / sp["auc"], **h})
            log(f"  seed={seed} {name}: zs={zs['auc']:.4f} spec={sp['auc']:.4f} ratio={zs['auc']/sp['auc']:.4f}")
        pd.DataFrame(rows).to_csv(os.path.join(RES, "controls_r1_raw.csv"), index=False, encoding="utf-8-sig")
    raw = pd.DataFrame(rows)
    agg = (raw.groupby("network").agg(n_test_pos=("n_test_pos", "first"),
                                      zero_shot_AUC=("zero_shot_AUC", "mean"), zs_sd=("zero_shot_AUC", "std"),
                                      specialist_AUC=("specialist_AUC", "mean"),
                                      transfer_ratio=("transfer_ratio", "mean"), ratio_sd=("transfer_ratio", "std"),
                                      CN=("CN", "first"), AA=("AA", "first")).reset_index())
    agg.to_csv(os.path.join(RES, "controls_r1.csv"), index=False, encoding="utf-8-sig")
    print(agg.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
