"""Cross-office / cross-taxonomy transfer on IPC networks of one emerging field filed at five patent offices."""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from transfer_v1 import (  # noqa: E402
    rollback_split_v2, load_domain, train_domain, evaluate,
    heuristic_baselines)

NTN = os.path.join(ROOT, "data", "ntn", "master.parquet")
OUT_ROOT = os.path.join(ROOT, "output", "graphs")
RES = os.path.join(ROOT, "output", "results")
SEEDS = [42, 43, 44]
EPOCHS = 300
OFFICES = ["CN", "US", "WO", "EP", "KR", "JP"]
MIN_TEST_POS = 30


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_office_graphs() -> dict:
    m = pd.read_parquet(NTN)
    cc = [c for c in m.columns if "" in c][0]
    m = m.dropna(subset=["filing_year"])
    m["filing_year"] = m["filing_year"].astype(int)
    stats = {}
    for off in OFFICES:
        sub = m[m[cc] == off]
        rows = []
        for fam, year, groups in zip(sub["family_key"], sub["filing_year"],
                                     sub["ipc_groups"]):
            gs = sorted({str(g) for g in groups})[:20]
            for i in range(len(gs)):
                for j in range(i + 1, len(gs)):
                    rows.append((year, gs[i], gs[j]))
        if not rows:
            continue
        e = (pd.DataFrame(rows, columns=["year", "src", "dst"])
             .groupby(["year", "src", "dst"]).size()
             .reset_index(name="weight"))
        lab = f"ntn_{off}"
        d = os.path.join(OUT_ROOT, lab)
        os.makedirs(d, exist_ok=True)
        e.to_csv(f"{d}/edges_yearly.csv", index=False, encoding="utf-8-sig")
        s = rollback_split_v2(e, lab, OUT_ROOT, cut=2018, val_until=2020,
                              test_until=2025)
        stats[off] = s
        log(f"{off}: {s}")
    return stats


def _noh04_subgraph(g_full) -> dict:
    inv = {i: n for n, i in g_full["idx"].items()}
    keep = np.array([not inv[i].startswith("H04")
                     for i in range(g_full["n"])])
    A = g_full["A"].tocsr()[keep][:, keep]
    z = np.zeros((0, 2), dtype=int)
    return {"label": "noH04", "A": A.tocsr(), "n": int(keep.sum()),
            "idx": {}, "_cache": {}, "val_pos": z, "val_neg": z,
            "test_pos": z, "test_neg": z}


def main():
    os.makedirs(RES, exist_ok=True)
    stats = build_office_graphs()

    g_full = load_domain(OUT_ROOT, "full_cpc_v2")
    g_no = _noh04_subgraph(g_full)
    log(f"noH04 pretraining graph: n={g_no['n']:,} "
        f"(full {g_full['n']:,})")

    rows = []
    for seed in SEEDS:
        m_gfm = train_domain(g_full, epochs=EPOCHS, seed=seed)
        m_no = train_domain(g_no, epochs=EPOCHS, seed=seed)
        for off in stats:
            g = load_domain(OUT_ROOT, f"ntn_{off}")
            n_pos = len(g["test_pos"])
            if n_pos < MIN_TEST_POS:
                log(f"  {off}: test_pos={n_pos} < {MIN_TEST_POS} - skip")
                continue
            r1 = evaluate(m_gfm, g, "test")
            r2 = evaluate(m_no, g, "test")
            spec_auc = np.nan
            if len(g["A"].data) >= 1000:
                m_sp = train_domain(g, epochs=EPOCHS, seed=seed)
                spec_auc = evaluate(m_sp, g, "test")["auc"]
            h = heuristic_baselines(g, "test") if seed == SEEDS[0] else {}
            rows.append({"seed": seed, "office": off, "n_test_pos": n_pos,
                         "GFM_AUC": r1["auc"], "GFM_noH04_AUC": r2["auc"],
                         "SPEC_AUC": spec_auc, **h})
            log(f"  seed={seed} {off}: GFM={r1['auc']:.4f} "
                f"noH04={r2['auc']:.4f} spec={spec_auc:.4f}")
        pd.DataFrame(rows).to_csv(f"{RES}/ntn_office_transfer_raw.csv",
                                  index=False, encoding="utf-8-sig")

    raw = pd.DataFrame(rows)
    agg = (raw.groupby("office")
           .agg(n_test_pos=("n_test_pos", "first"),
                GFM_AUC=("GFM_AUC", "mean"), GFM_sd=("GFM_AUC", "std"),
                GFM_noH04_AUC=("GFM_noH04_AUC", "mean"),
                SPEC_AUC=("SPEC_AUC", "mean"),
                CN=("CN", "first"), AA=("AA", "first"))
           .reset_index())
    agg.to_csv(f"{RES}/ntn_office_transfer.csv", index=False,
               encoding="utf-8-sig")
    print(agg.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
