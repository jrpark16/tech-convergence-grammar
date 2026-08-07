"""Non-knowledge control: zero-shot transfer to temporal social interaction networks (SNAP datasets)."""

from __future__ import annotations

import gzip
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from transfer_v1 import (  # noqa: E402
    rollback_split_v2, load_domain, train_domain, evaluate,
    heuristic_baselines)

DATA = os.path.join(ROOT, "data", "control")
OUT_ROOT = os.path.join(ROOT, "output", "graphs")
RES = os.path.join(ROOT, "output", "results")
SEEDS = [42, 43, 44]
EPOCHS = 300

SETS = {
    "collegemsg": {
        "url": "https://snap.stanford.edu/data/CollegeMsg.txt.gz",
        "sep": " ", "cols": (0, 1, 2), "header": None,
        "bins": 13,
        "cut": 8, "val_until": 10, "test_until": 13,
    },
    "bitcoinotc": {
        "url": "https://snap.stanford.edu/data/soc-sign-bitcoinotc.csv.gz",
        "sep": ",", "cols": (0, 1, 3), "header": None,
        "bins": None,
        "cut": 2013, "val_until": 2014, "test_until": 2016,
    },
    "mathoverflow": {
        "url": "https://snap.stanford.edu/data/sx-mathoverflow.txt.gz",
        "sep": " ", "cols": (0, 1, 2), "header": None,
        "bins": None,
        "cut": 2013, "val_until": 2014, "test_until": 2016,
    },
}


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch(name: str, url: str) -> str:
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, os.path.basename(url))
    if not os.path.exists(path):
        log(f"download {url}")
        urllib.request.urlretrieve(url, path)
    return path


def build_edges(name: str, cfg: dict) -> pd.DataFrame:
    path = fetch(name, cfg["url"])
    with gzip.open(path, "rt") as fh:
        df = pd.read_csv(fh, sep=cfg["sep"], header=cfg["header"],
                         usecols=list(cfg["cols"]),
                         names=["u", "v", "t"][:3])
    df = df.dropna()
    df = df[df["u"] != df["v"]]
    if cfg["bins"]:
        t0, t1 = df["t"].min(), df["t"].max()
        df["year"] = np.minimum(
            ((df["t"] - t0) / (t1 - t0 + 1) * cfg["bins"]).astype(int) + 1,
            cfg["bins"])
    else:
        df["year"] = pd.to_datetime(df["t"], unit="s").dt.year
    a = np.minimum(df["u"], df["v"])
    b = np.maximum(df["u"], df["v"])
    e = (pd.DataFrame({"year": df["year"], "src": a, "dst": b})
         .groupby(["year", "src", "dst"]).size().reset_index(name="weight"))
    log(f"{name}: nodes~{len(set(e['src']) | set(e['dst'])):,}, "
        f"year-pairs {len(e):,}, span {e['year'].min()}-{e['year'].max()}")
    return e


def main():
    os.makedirs(RES, exist_ok=True)

    graphs = {}
    for name, cfg in SETS.items():
        e = build_edges(name, cfg)
        lab = f"ctrl_{name}"
        d = os.path.join(OUT_ROOT, lab)
        os.makedirs(d, exist_ok=True)
        e.to_csv(f"{d}/edges_yearly.csv", index=False, encoding="utf-8-sig")
        s = rollback_split_v2(e, lab, OUT_ROOT, cut=cfg["cut"],
                              val_until=cfg["val_until"],
                              test_until=cfg["test_until"])
        log(f"  split: {s}")
        graphs[name] = load_domain(OUT_ROOT, lab)

    g_full = load_domain(OUT_ROOT, "full_cpc_v2")
    rows = []
    for seed in SEEDS:
        t0 = time.time()
        m = train_domain(g_full, epochs=EPOCHS, seed=seed)
        log(f"patent GFM seed={seed} ({time.time()-t0:.0f}s)")
        for name, g in graphs.items():
            if len(g["test_pos"]) < 30:
                log(f"  {name}: test_pos={len(g['test_pos'])} - skip")
                continue
            zs = evaluate(m, g, "test")
            sp = train_domain(g, epochs=EPOCHS, seed=seed)
            sp_r = evaluate(sp, g, "test")
            h = heuristic_baselines(g, "test") if seed == SEEDS[0] else {}
            rows.append({"seed": seed, "network": name,
                         "n_test_pos": len(g["test_pos"]),
                         "GFM_zeroshot_AUC": zs["auc"],
                         "specialist_AUC": sp_r["auc"],
                         "transfer_ratio": zs["auc"] / sp_r["auc"], **h})
            log(f"  seed={seed} {name}: zs={zs['auc']:.4f} "
                f"spec={sp_r['auc']:.4f} ratio={zs['auc']/sp_r['auc']:.4f}")
        pd.DataFrame(rows).to_csv(f"{RES}/control_nonknowledge_raw.csv",
                                  index=False, encoding="utf-8-sig")

    raw = pd.DataFrame(rows)
    agg = (raw.groupby("network")
           .agg(n_test_pos=("n_test_pos", "first"),
                GFM_zeroshot_AUC=("GFM_zeroshot_AUC", "mean"),
                GFM_sd=("GFM_zeroshot_AUC", "std"),
                specialist_AUC=("specialist_AUC", "mean"),
                transfer_ratio=("transfer_ratio", "mean"),
                ratio_sd=("transfer_ratio", "std"),
                CN=("CN", "first"), AA=("AA", "first"))
           .reset_index())
    agg.to_csv(f"{RES}/control_nonknowledge.csv", index=False,
               encoding="utf-8-sig")
    print(agg.round(4).to_string(index=False), flush=True)
    log("knowledge-target reference ratios: LODO domains 1.018, "
        "subclass 0.971, science 0.965")


if __name__ == "__main__":
    main()
