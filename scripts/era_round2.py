"""Era invariance: models trained at seven historical cutoffs, evaluated on the same modern test window."""

from __future__ import annotations

import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from transfer_v1 import load_domain, train_domain, evaluate  # noqa: E402
from semantic_v1 import train_condition, eval_condition  # noqa: E402

OUT_ROOT = os.path.join(ROOT, "output", "graphs")
RES = os.path.join(ROOT, "output", "results")
CUTS = [1980, 1985, 1990, 1995, 2000, 2005, 2012]
SEEDS_STRUCT = [42, 43, 44, 45, 46]
SEEDS_BOTH = [42, 43, 44]
CUTS_BOTH = [1980, 1990, 2000, 2012]
EPOCHS = 300


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def glabel(cut: int) -> str:
    return "full_cpc_hist_v2" if cut == 2012 else f"full_cpc_hist_cut{cut}"


def main():
    os.makedirs(RES, exist_ok=True)
    g_hist = load_domain(OUT_ROOT, "full_cpc_hist_v2")
    task_modern = {"pos": g_hist["test_pos"], "neg": g_hist["test_neg"],
                   "n_pos": len(g_hist["test_pos"])}
    rows = []
    for cut in CUTS:
        g_era = g_hist if cut == 2012 else load_domain(OUT_ROOT, glabel(cut))
        task_local = {"pos": g_era["test_pos"], "neg": g_era["test_neg"],
                      "n_pos": len(g_era["test_pos"])}
        for seed in SEEDS_STRUCT:
            t0 = time.time()
            m = train_domain(g_era, epochs=EPOCHS, seed=seed)
            r = evaluate(m, g_hist, "test")
            loc = evaluate(m, g_era, "test")
            rows.append({"recipe": "STRUCT", "train_cut": cut, "seed": seed,
                         "n_nodes": g_era["n"],
                         "modern_AUC": r["auc"], "modern_AP": r["ap"],
                         "local_AUC": loc["auc"]})
            log(f"STRUCT cut={cut} seed={seed}: modern={r['auc']:.4f} "
                f"({time.time()-t0:.0f}s)")
        if cut in CUTS_BOTH:
            for seed in SEEDS_BOTH:
                t0 = time.time()
                m = train_condition(g_era, "BOTH", "T2",
                                    epochs=EPOCHS, seed=seed)
                auc_m = eval_condition(m, g_hist, task_modern)
                auc_l = eval_condition(m, g_era, task_local)
                rows.append({"recipe": "BOTH", "train_cut": cut,
                             "seed": seed, "n_nodes": g_era["n"],
                             "modern_AUC": auc_m, "modern_AP": None,
                             "local_AUC": auc_l})
                log(f"BOTH cut={cut} seed={seed}: modern={auc_m:.4f} "
                    f"({time.time()-t0:.0f}s)")
        pd.DataFrame(rows).to_csv(f"{RES}/e2r2_raw.csv", index=False,
                                  encoding="utf-8-sig")

    raw = pd.DataFrame(rows)
    agg = (raw.groupby(["recipe", "train_cut"])
           .agg(n_nodes=("n_nodes", "first"),
                modern_AUC=("modern_AUC", "mean"),
                modern_AUC_sd=("modern_AUC", "std"),
                local_AUC=("local_AUC", "mean"))
           .reset_index())
    agg.to_csv(f"{RES}/e2r2_summary.csv", index=False, encoding="utf-8-sig")
    print(agg.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
