"""
Era experiment under both recipes and both negative regimes.

Models are trained on the full-history co-classification network truncated
at seven cutoffs (1980 ... 2012) and all evaluated on one modern task: the
test positives of the 2012 split (pairs absent from the network up to 2012
that reach support three in 2016-2018), scored on the 2012 network. Each
model is also evaluated on its own era's test set (era-local).

  STRUCT  structural recipe (train_domain: no pair features, uniformly
          random training negatives)
  BOTH    main recipe (structure + four pair features, degree-matched
          training negatives)

Both are evaluated under random and degree-matched test negatives, five
seeds each. Output: output/results_r1/era_r1_raw.csv, era_r1_summary.csv.
The run is resumable.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import torch

from r1_common import GRAPHS, RES, SEEDS, log                         # adds src to sys.path
from transfer_v1 import load_domain, train_domain, structural_features, _norm_adj, DEVICE
from semantic_v1 import train_condition
from r1_lodo import degmatch_negs, auc, score_pairs

CUTS = [1980, 1985, 1990, 1995, 2000, 2005, 2012]
EPOCHS = 300
RAW = os.path.join(RES, "era_r1_raw.csv")


def glabel(cut: int) -> str:
    return "full_cpc_hist_v2" if cut == 2012 else f"full_cpc_hist_cut{cut}"


@torch.no_grad()
def score_struct(model, g: dict, arr: np.ndarray) -> np.ndarray:
    cache = g.setdefault("_cache", {})
    if "x" not in cache:
        cache["x"] = torch.tensor(structural_features(g["A"])).to(DEVICE)
        cache["P"] = _norm_adj(g["A"])
    model.eval()
    h = model.encode(cache["x"], cache["P"])
    return model.score(h, torch.tensor(arr, dtype=torch.long).to(DEVICE)).cpu().numpy()


def task_of(g: dict) -> dict:
    return {"pos": g["test_pos"], "neg_rand": g["test_neg"], "neg_deg": degmatch_negs(g)}


def main():
    done = set()
    if os.path.exists(RAW):
        d = pd.read_csv(RAW)
        done = set(zip(d.recipe, d.train_cut, d.seed))
    g_hist = load_domain(GRAPHS, glabel(2012))
    t_modern = task_of(g_hist)
    log(f"modern task: pos={len(t_modern['pos'])} deg-negs={len(t_modern['neg_deg'])}")
    for cut in CUTS:
        g_era = g_hist if cut == 2012 else load_domain(GRAPHS, glabel(cut))
        t_local = t_modern if cut == 2012 else task_of(g_era)
        for seed in SEEDS:
            for recipe in ("STRUCT", "BOTH"):
                if (recipe, cut, seed) in done:
                    continue
                t0 = time.time()
                if recipe == "STRUCT":
                    m = train_domain(g_era, epochs=EPOCHS, seed=seed)
                    sc = score_struct
                else:
                    m = train_condition(g_era, "BOTH", "T2", epochs=EPOCHS, seed=seed)
                    sc = score_pairs
                rows = []
                for task, g, t in (("modern", g_hist, t_modern), ("local", g_era, t_local)):
                    s = {k: sc(m, g, t[k]) for k in ("pos", "neg_rand", "neg_deg")}
                    for reg in ("rand", "deg"):
                        rows.append({"recipe": recipe, "train_cut": cut, "seed": seed, "task": task,
                                     "regime": reg, "n_pos": len(t["pos"]), "n_nodes": g_era["n"],
                                     "n_train_edges": int(g_era["A"].nnz // 2),
                                     "auc": auc(s["pos"], s[f"neg_{reg}"])})
                pd.DataFrame(rows).to_csv(RAW, mode="a", header=not os.path.exists(RAW), index=False,
                                          encoding="utf-8")
                r = {(x["task"], x["regime"]): x["auc"] for x in rows}
                log(f"  cut={cut} seed={seed} {recipe}: modern rand={r[('modern', 'rand')]:.4f} "
                    f"deg={r[('modern', 'deg')]:.4f} ({time.time() - t0:.0f}s)")
    d = pd.read_csv(RAW)
    s = (d.groupby(["recipe", "train_cut", "task", "regime"])
         .agg(auc_mean=("auc", "mean"), auc_sd=("auc", "std"), n_seeds=("seed", "nunique"),
              n_pos=("n_pos", "first"), n_nodes=("n_nodes", "first"),
              n_train_edges=("n_train_edges", "first")).reset_index())
    s.to_csv(os.path.join(RES, "era_r1_summary.csv"), index=False, encoding="utf-8")
    print(s[s.task == "modern"].pivot_table(index=["recipe", "train_cut"], columns="regime",
                                            values="auc_mean").round(4).to_string())
    log("all done")


if __name__ == "__main__":
    main()
