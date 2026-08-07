"""Decision experiment: single model and leave-one-domain-out zero-shot vs specialists under dual negative regimes."""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from transfer_v1 import load_domain, heuristic_baselines  # noqa: E402
from semantic_v1 import (  # noqa: E402
    train_condition, train_multi_condition, eval_condition)
from hardtask_v1 import sample_negatives  # noqa: E402

OUT_ROOT = os.path.join(ROOT, "output", "graphs")
RES = os.path.join(ROOT, "output", "results")
SEEDS = [42, 43, 44]
EPOCHS = 300
EPOCHS_MULTI = 400


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def degmatch_negs(g: dict, seed: int = 42) -> np.ndarray:
    """     (train·val·test  excluded)."""
    A = g["A"].tocoo()
    up = A.row < A.col
    known = set(zip(A.row[up], A.col[up]))
    for arr in (g["val_pos"], g["test_pos"]):
        known |= {(min(a, b), max(a, b)) for a, b in arr}
    return sample_negatives(g["A"].tocsr(), g["test_pos"], "degmatch",
                            known, seed=seed)


def main():
    os.makedirs(RES, exist_ok=True)
    doms = {x[4:]: load_domain(OUT_ROOT, x)
            for x in sorted(os.listdir(OUT_ROOT)) if x.startswith("dom_")}
    labs = list(doms)
    log(f"domains: {labs}")

    tasks = {}
    heur_rows = []
    for lab, g in doms.items():
        neg_deg = degmatch_negs(g)
        tasks[lab] = {
            "rand": {"pos": g["test_pos"], "neg": g["test_neg"],
                     "n_pos": len(g["test_pos"])},
            "deg": {"pos": g["test_pos"], "neg": neg_deg,
                    "n_pos": len(g["test_pos"])}}
        h_rand = heuristic_baselines(g, "test")
        h_deg = heuristic_baselines({**g, "test_neg": neg_deg}, "test")
        heur_rows.append({"domain": lab,
                          **{f"rand_{k}": v for k, v in h_rand.items()},
                          **{f"deg_{k}": v for k, v in h_deg.items()}})
        log(f"  {lab}: CN rand={h_rand['CN']:.4f} deg={h_deg['CN']:.4f}")
    pd.DataFrame(heur_rows).to_csv(f"{RES}/e1r3_heuristics.csv",
                                   index=False, encoding="utf-8-sig")

    rows = []
    for seed in SEEDS:
        t0 = time.time()
        log(f"seed={seed}: MULTI11 training")
        m_all = train_multi_condition(list(doms.values()), "BOTH", "T2",
                                      epochs=EPOCHS_MULTI, seed=seed,
                                      balanced=True)
        for lab in labs:
            g = doms[lab]
            log(f"  seed={seed} {lab}: LODO+SPEC training "
                f"({time.time()-t0:.0f}s)")
            m_lodo = train_multi_condition(
                [doms[o] for o in labs if o != lab], "BOTH", "T2",
                epochs=EPOCHS_MULTI, seed=seed, balanced=True)
            m_spec = train_condition(g, "BOTH", "T2",
                                     epochs=EPOCHS, seed=seed)
            for regime in ("rand", "deg"):
                t = tasks[lab][regime]
                rows.append({
                    "seed": seed, "domain": lab, "regime": regime,
                    "MULTI11": eval_condition(m_all, g, t),
                    "LODO": eval_condition(m_lodo, g, t),
                    "SPEC": eval_condition(m_spec, g, t)})
        pd.DataFrame(rows).to_csv(f"{RES}/e1r3_raw.csv", index=False,
                                  encoding="utf-8-sig")

    raw = pd.DataFrame(rows)
    agg = (raw.groupby(["regime", "domain"])
           [["MULTI11", "LODO", "SPEC"]].agg(["mean", "std"]))
    agg.columns = ["_".join(c) for c in agg.columns]
    agg = agg.reset_index()
    agg["MULTI11_vs_SPEC"] = agg["MULTI11_mean"] / agg["SPEC_mean"]
    agg["LODO_vs_SPEC"] = agg["LODO_mean"] / agg["SPEC_mean"]
    agg.to_csv(f"{RES}/e1r3_summary.csv", index=False, encoding="utf-8-sig")

    for regime in ("rand", "deg"):
        s = agg[agg["regime"] == regime]
        log(f"=== {regime}: MULTI11={s['MULTI11_mean'].mean():.4f} "
            f"LODO={s['LODO_mean'].mean():.4f} "
            f"SPEC={s['SPEC_mean'].mean():.4f} | "
            f"M/S={s['MULTI11_vs_SPEC'].mean():.4f} "
            f"L/S={s['LODO_vs_SPEC'].mean():.4f}")


if __name__ == "__main__":
    main()
