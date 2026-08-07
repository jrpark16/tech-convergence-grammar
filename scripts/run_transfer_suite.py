"""Main transfer suite: domain zero-shot (E1), era transfer (E2), resolution transfer (E3) and section scaling (E4)."""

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

from transfer_v1 import (  # noqa: E402
    load_domain, train_domain, evaluate, heuristic_baselines)

OUT_ROOT = os.path.join(ROOT, "output", "graphs")
RES = os.path.join(ROOT, "output", "results")
SECTION_ORDER = ["H", "G", "B", "A", "C", "F", "Y", "E", "D"]

EPOCHS = 300
SEEDS = [42]


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def domain_labels() -> list[str]:
    return sorted(x[4:] for x in os.listdir(OUT_ROOT)
                  if x.startswith("dom_"))


def load_if_reference() -> pd.DataFrame:
    tr = pd.read_csv(os.path.join(ROOT, "reference", 
                                  "transfer_raw.csv"), index_col=0)
    lodo = pd.read_csv(os.path.join(ROOT, "reference", 
                                    "lodo.csv"))
    ref = pd.DataFrame({
        "domain": tr.index,
        "IF_specialist_AUC": [tr.loc[d, d] for d in tr.index]})
    return ref.merge(
        lodo.rename(columns={"held_out": "domain",
                             "zero_shot_AUC": "IF_LODO_zeroshot_AUC"})
        [["domain", "IF_LODO_zeroshot_AUC"]], on="domain", how="left")


_PRETRAIN_CACHE: dict = {}


def pretrain_full(seed: int):
    """ pretrain  (E1·E3   )."""
    if seed not in _PRETRAIN_CACHE:
        g_full = load_domain(OUT_ROOT, "full_cpc_v2")
        t0 = time.time()
        m = train_domain(g_full, epochs=EPOCHS, seed=seed)
        log(f"  pretrain seed={seed} done ({time.time()-t0:.0f}s)")
        _PRETRAIN_CACHE[seed] = (m, g_full)
    return _PRETRAIN_CACHE[seed]


def e1_domain_zeroshot(doms: dict) -> pd.DataFrame:
    raw = []
    for seed in SEEDS:
        m, g_full = pretrain_full(seed)
        self_auc = evaluate(m, g_full, "test")["auc"]
        log(f"  E1 seed={seed} self AUC={self_auc:.4f}")
        for lab, g in doms.items():
            r = evaluate(m, g, "test")
            raw.append({"seed": seed, "domain": lab,
                        "GFM_zeroshot_AUC": r["auc"],
                        "GFM_zeroshot_AP": r["ap"],
                        "n_test_pos": r["n_pos"]})
    rawdf = pd.DataFrame(raw)
    rawdf.to_csv(f"{RES}/e1_domain_zeroshot_raw.csv", index=False,
                 encoding="utf-8-sig")

    agg = (rawdf.groupby("domain")
           .agg(GFM_zeroshot_AUC=("GFM_zeroshot_AUC", "mean"),
                GFM_zeroshot_AUC_sd=("GFM_zeroshot_AUC", "std"),
                GFM_zeroshot_AP=("GFM_zeroshot_AP", "mean"),
                n_test_pos=("n_test_pos", "first"))
           .reset_index())
    heur = []
    for lab, g in doms.items():
        heur.append({"domain": lab, **heuristic_baselines(g, "test")})
    df = (agg.merge(pd.DataFrame(heur), on="domain")
          .merge(load_if_reference(), on="domain", how="left"))
    df["vs_specialist"] = df["GFM_zeroshot_AUC"] / df["IF_specialist_AUC"]
    df["vs_LODO"] = df["GFM_zeroshot_AUC"] / df["IF_LODO_zeroshot_AUC"]
    for _, r in df.iterrows():
        log(f"  E1 {r['domain']}: AUC={r['GFM_zeroshot_AUC']:.4f}"
            f"±{r['GFM_zeroshot_AUC_sd']:.4f} "
            f"vs_spec={r['vs_specialist']:.3f}")
    return df


def e2_era_transfer() -> pd.DataFrame:
    g_hist = load_domain(OUT_ROOT, "full_cpc_hist_v2")
    raw = []
    for cut in (1985, 1995, 2005, 2012):
        lab = ("full_cpc_hist_v2" if cut == 2012
               else f"full_cpc_hist_cut{cut}")
        g_era = g_hist if cut == 2012 else load_domain(OUT_ROOT, lab)
        for seed in SEEDS:
            m = train_domain(g_era, epochs=EPOCHS, seed=seed)
            modern = evaluate(m, g_hist, "test")
            local = evaluate(m, g_era, "test")
            raw.append({"seed": seed, "train_cut": cut,
                        "n_nodes": g_era["n"],
                        "modern_test_AUC": modern["auc"],
                        "modern_test_AP": modern["ap"],
                        "era_local_test_AUC": local["auc"]})
            log(f"  E2 cut={cut} seed={seed}: modern={modern['auc']:.4f} "
                f"local={local['auc']:.4f}")
    rawdf = pd.DataFrame(raw)
    rawdf.to_csv(f"{RES}/e2_era_transfer_raw.csv", index=False,
                 encoding="utf-8-sig")
    return (rawdf.groupby("train_cut")
            .agg(n_nodes=("n_nodes", "first"),
                 modern_test_AUC=("modern_test_AUC", "mean"),
                 modern_test_AUC_sd=("modern_test_AUC", "std"),
                 modern_test_AP=("modern_test_AP", "mean"),
                 era_local_test_AUC=("era_local_test_AUC", "mean"))
            .reset_index())


def e3_granularity(doms: dict) -> pd.DataFrame:
    g_sub = load_domain(OUT_ROOT, "full_subclass_v2")
    rows = []
    for seed in SEEDS:
        m, g_full = pretrain_full(seed)
        zs = evaluate(m, g_sub, "test")
        spec = train_domain(g_sub, epochs=EPOCHS, seed=seed)
        sp_r = evaluate(spec, g_sub, "test")
        up = evaluate(spec, g_full, "test")
        rows.append({"seed": seed,
                     "GFM_maingroup_to_subclass_AUC": zs["auc"],
                     "subclass_specialist_AUC": sp_r["auc"],
                     "subclass_to_maingroup_AUC": up["auc"],
                     "n_test_pos_subclass": zs["n_pos"]})
        log(f"  E3 seed={seed}: down={zs['auc']:.4f} "
            f"spec={sp_r['auc']:.4f} up={up['auc']:.4f}")
    rawdf = pd.DataFrame(rows)
    rawdf.to_csv(f"{RES}/e3_granularity_raw.csv", index=False,
                 encoding="utf-8-sig")
    h = heuristic_baselines(g_sub, "test")
    out = rawdf.drop(columns="seed").mean().to_frame().T
    for k, v in h.items():
        out[f"subclass_{k}"] = v
    return out


def _section_subgraph(g_full, sections: list[str]) -> dict:
    inv = {i: n for n, i in g_full["idx"].items()}
    keep = np.array([inv[i][0] in sections for i in range(g_full["n"])])
    A = g_full["A"].tocsr()[keep][:, keep]
    z = np.zeros((0, 2), dtype=int)
    return {"label": "+".join(sections), "A": A.tocsr(),
            "n": int(keep.sum()), "idx": {}, "_cache": {},
            "val_pos": z, "val_neg": z, "test_pos": z, "test_neg": z}


def e4_scaling(doms: dict) -> pd.DataFrame:
    g_full = load_domain(OUT_ROOT, "full_cpc_v2")
    raw = []
    for k in range(1, len(SECTION_ORDER) + 1):
        secs = SECTION_ORDER[:k]
        g_sub = _section_subgraph(g_full, secs)
        n_edges = int(g_sub["A"].nnz // 2)
        for seed in SEEDS:
            m = train_domain(g_sub, epochs=EPOCHS, seed=seed)
            aucs = {lab: evaluate(m, g, "test")["auc"]
                    for lab, g in doms.items()}
            raw.append({"seed": seed, "k_sections": k,
                        "sections": "".join(secs), "n_nodes": g_sub["n"],
                        "n_train_edges": n_edges,
                        "mean_domain_AUC": float(np.mean(list(aucs.values()))),
                        **{f"AUC_{lab}": v for lab, v in aucs.items()}})
            log(f"  E4 {''.join(secs)} seed={seed}: "
                f"mean={raw[-1]['mean_domain_AUC']:.4f}")
    rawdf = pd.DataFrame(raw)
    rawdf.to_csv(f"{RES}/e4_scaling_curve_raw.csv", index=False,
                 encoding="utf-8-sig")
    return (rawdf.groupby(["k_sections", "sections"])
            .agg(n_nodes=("n_nodes", "first"),
                 n_train_edges=("n_train_edges", "first"),
                 mean_domain_AUC=("mean_domain_AUC", "mean"),
                 mean_domain_AUC_sd=("mean_domain_AUC", "std"))
            .reset_index())


def main(stages: set[str]):
    os.makedirs(RES, exist_ok=True)
    t0 = time.time()
    doms = {lab: load_domain(OUT_ROOT, f"dom_{lab}")
            for lab in domain_labels()}
    log(f"domains={list(doms)} epochs={EPOCHS} seeds={SEEDS}")
    summary = {"seeds": SEEDS, "epochs": EPOCHS}

    if "e1" in stages:
        log("E1  zero-shot")
        e1 = e1_domain_zeroshot(doms)
        e1.to_csv(f"{RES}/e1_domain_zeroshot.csv", index=False,
                  encoding="utf-8-sig")
        summary.update({
            "E1_mean_zeroshot_AUC": float(e1["GFM_zeroshot_AUC"].mean()),
            "E1_mean_vs_specialist": float(e1["vs_specialist"].mean()),
            "E1_mean_vs_LODO": float(e1["vs_LODO"].mean())})

    if "e2" in stages:
        log("E2  ")
        e2 = e2_era_transfer()
        e2.to_csv(f"{RES}/e2_era_transfer.csv", index=False,
                  encoding="utf-8-sig")
        summary["E2_modern_AUC_by_cut"] = dict(zip(
            e2["train_cut"].astype(str), e2["modern_test_AUC"].round(4)))

    if "e3" in stages:
        log("E3  ")
        e3 = e3_granularity(doms)
        e3.to_csv(f"{RES}/e3_granularity.csv", index=False,
                  encoding="utf-8-sig")
        summary["E3_maingroup_to_subclass_AUC"] = \
            float(e3["GFM_maingroup_to_subclass_AUC"].iloc[0])

    if "e4" in stages:
        log("E4  ")
        e4 = e4_scaling(doms)
        e4.to_csv(f"{RES}/e4_scaling_curve.csv", index=False,
                  encoding="utf-8-sig")
        summary["E4_mean_AUC_by_k"] = dict(zip(
            e4["sections"], e4["mean_domain_AUC"].round(4)))

    summary["runtime_sec"] = round(time.time() - t0, 1)
    tag = "_".join(sorted(stages))
    with open(f"{RES}/suite_summary_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log(f"done in {summary['runtime_sec']}s")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="e1,e2,e3,e4")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--seeds", default="42")
    a = ap.parse_args()
    EPOCHS = a.epochs
    SEEDS = [int(s) for s in a.seeds.split(",")]
    main(set(a.stages.split(",")))
