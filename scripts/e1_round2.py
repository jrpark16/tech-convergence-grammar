"""Recipe comparison: full-graph vs multi-domain joint pre-training, structural vs structural+semantic features."""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from transfer_v1 import load_domain  # noqa: E402
from semantic_v1 import (  # noqa: E402
    train_condition, train_multi_condition, eval_condition)

OUT_ROOT = os.path.join(ROOT, "output", "graphs")
RES = os.path.join(ROOT, "output", "results")
SEEDS = [42, 43, 44]
EPOCHS = 300
EPOCHS_MULTI = 400


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def task_of(g: dict) -> dict:
    return {"pos": g["test_pos"], "neg": g["test_neg"],
            "n_pos": len(g["test_pos"])}


def main():
    os.makedirs(RES, exist_ok=True)
    g_full = load_domain(OUT_ROOT, "full_cpc_v2")
    doms = {x[4:]: load_domain(OUT_ROOT, x)
            for x in sorted(os.listdir(OUT_ROOT)) if x.startswith("dom_")}
    tasks = {lab: task_of(g) for lab, g in doms.items()}
    log(f"graphs ready: full n={g_full['n']:,}, domains={len(doms)}")

    rows = []
    for seed in SEEDS:
        t0 = time.time()
        log(f"seed={seed}: FULL_STRUCT training")
        m_fs = train_condition(g_full, "STRUCT", level="T2",
                               epochs=EPOCHS, seed=seed)
        log(f"  ({time.time()-t0:.0f}s) FULL_BOTH training")
        m_fb = train_condition(g_full, "BOTH", level="T2",
                               epochs=EPOCHS, seed=seed)
        log(f"  ({time.time()-t0:.0f}s) MULTI11_BOTH training")
        m_mb = train_multi_condition(list(doms.values()), "BOTH",
                                     level="T2", epochs=EPOCHS_MULTI,
                                     seed=seed, balanced=True)
        log(f"  ({time.time()-t0:.0f}s) domain evaluation")
        for lab, g in doms.items():
            t = tasks[lab]
            m_sp = train_condition(g, "BOTH", level="T2",
                                   epochs=EPOCHS, seed=seed)
            rows.append({
                "seed": seed, "domain": lab,
                "FULL_STRUCT": eval_condition(m_fs, g, t),
                "FULL_BOTH": eval_condition(m_fb, g, t),
                "MULTI11_BOTH": eval_condition(m_mb, g, t),
                "SPEC_BOTH": eval_condition(m_sp, g, t)})
            r = rows[-1]
            log(f"    {lab}: FS={r['FULL_STRUCT']:.4f} "
                f"FB={r['FULL_BOTH']:.4f} MB={r['MULTI11_BOTH']:.4f} "
                f"SP={r['SPEC_BOTH']:.4f}")

    raw = pd.DataFrame(rows)
    raw.to_csv(f"{RES}/e1r2_raw.csv", index=False, encoding="utf-8-sig")

    agg = raw.groupby("domain").agg(
        **{f"{c}{s}": (c, f) for c in
           ["FULL_STRUCT", "FULL_BOTH", "MULTI11_BOTH", "SPEC_BOTH"]
           for s, f in [("", "mean"), ("_sd", "std")]}).reset_index()
    tr = pd.read_csv(os.path.join(ROOT, "reference", 
                                  "transfer_raw.csv"), index_col=0)
    agg["IF_specialist_STRUCT"] = agg["domain"].map(
        {d: tr.loc[d, d] for d in tr.index})
    for c in ["FULL_BOTH", "MULTI11_BOTH"]:
        agg[f"{c}_vs_spec"] = agg[c] / agg["SPEC_BOTH"]
    agg.to_csv(f"{RES}/e1r2_summary.csv", index=False, encoding="utf-8-sig")

    log("=== summary ===")
    for c in ["FULL_STRUCT", "FULL_BOTH", "MULTI11_BOTH", "SPEC_BOTH"]:
        log(f"  {c}: mean AUC={agg[c].mean():.4f}")
    log(f"  FULL_BOTH vs SPEC_BOTH: {agg['FULL_BOTH_vs_spec'].mean():.4f}")
    log(f"  MULTI11_BOTH vs SPEC_BOTH: "
        f"{agg['MULTI11_BOTH_vs_spec'].mean():.4f}")


if __name__ == "__main__":
    main()
