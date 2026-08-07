"""Full-graph-context evaluation of domain test pairs with leakage-conservative filtering."""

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
    load_domain, train_domain, evaluate, heuristic_baselines)

OUT_ROOT = os.path.join(ROOT, "output", "graphs")
RES = os.path.join(ROOT, "output", "results")
EPOCHS = 300
SEEDS = [42, 43, 44]


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def map_pairs(g_full, dom_dir: str, name: str,
              train_pairs: set) -> tuple[np.ndarray, int, int]:
    p = pd.read_csv(os.path.join(dom_dir, f"{name}.csv"))
    idx = g_full["idx"]
    m = p["src"].isin(idx) & p["dst"].isin(idx)
    n_unmapped = int((~m).sum())
    p = p[m]
    pairs, n_leak = [], 0
    for s, d in zip(p["src"].map(idx), p["dst"].map(idx)):
        key = (min(s, d), max(s, d))
        if key in train_pairs:
            n_leak += 1
        else:
            pairs.append(key)
    arr = (np.array(pairs, dtype=int) if pairs
           else np.zeros((0, 2), dtype=int))
    return arr, n_leak, n_unmapped


def main():
    os.makedirs(RES, exist_ok=True)
    g_full = load_domain(OUT_ROOT, "full_cpc_v2")
    Au = g_full["A"].tocoo()
    train_pairs = {(min(r, c), max(r, c))
                   for r, c in zip(Au.row, Au.col)}
    log(f"full train pairs: {len(train_pairs):,}")

    doms = sorted(x for x in os.listdir(OUT_ROOT) if x.startswith("dom_"))
    models = {}
    for seed in SEEDS:
        t0 = time.time()
        models[seed] = train_domain(g_full, epochs=EPOCHS, seed=seed)
        log(f"pretrain seed={seed} ({time.time()-t0:.0f}s)")

    rows = []
    for dlab in doms:
        lab = dlab[4:]
        ddir = os.path.join(OUT_ROOT, dlab)
        pos, leak_p, um_p = map_pairs(g_full, ddir, "split_test_pos",
                                      train_pairs)
        neg, leak_n, um_n = map_pairs(g_full, ddir, "split_test_neg",
                                      train_pairs)
        if len(pos) < 50 or len(neg) < 50:
            log(f"  {lab}: too few pairs (pos={len(pos)}, neg={len(neg)}) — skipped")
            continue
        g_ctx = {**g_full, "test_pos": pos, "test_neg": neg}
        h = heuristic_baselines(g_ctx, "test")
        aucs = [evaluate(models[s], g_ctx, "test")["auc"] for s in SEEDS]
        rows.append({"domain": lab,
                     "GFM_fullctx_AUC": float(np.mean(aucs)),
                     "GFM_fullctx_AUC_sd": float(np.std(aucs, ddof=1)),
                     "n_pos_kept": len(pos), "n_pos_leak_excluded": leak_p,
                     "n_neg_leak_excluded": leak_n,
                     **{f"fullctx_{k}": v for k, v in h.items()}})
        log(f"  {lab}: AUC={rows[-1]['GFM_fullctx_AUC']:.4f} "
            f"(pos kept {len(pos):,}, leak-excl {leak_p:,})")

    df = pd.DataFrame(rows)
    tr = pd.read_csv(os.path.join(ROOT, "reference", 
                                  "transfer_raw.csv"), index_col=0)
    df["IF_specialist_AUC"] = df["domain"].map(
        {d: tr.loc[d, d] for d in tr.index})
    df["vs_specialist"] = df["GFM_fullctx_AUC"] / df["IF_specialist_AUC"]
    df.to_csv(f"{RES}/e1b_fullcontext.csv", index=False,
              encoding="utf-8-sig")
    log(f"mean fullctx AUC={df['GFM_fullctx_AUC'].mean():.4f}, "
        f"mean vs_specialist={df['vs_specialist'].mean():.4f}")


if __name__ == "__main__":
    main()
