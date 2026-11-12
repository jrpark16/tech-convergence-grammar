"""
Analysis of the leave-one-domain-out score logs written by r1_lodo.py.

Outputs (output/results_r1/):
  lodo_r1_summary.csv   AUC per domain x regime x model: mean and s.d. over
                        seeds, ratio to the in-domain specialist
  lodo_r1_pooled.csv    the same pooled over the eleven domains
  lodo_r1_paired.csv    paired bootstrap of AUC differences on the shared
                        test pairs (B resamples of positives and negatives,
                        the same resample applied to both models, averaged
                        over seeds), 95% percentile intervals and
                        non-inferiority verdicts at prespecified margins
  lodo_r1_strata.csv    AUC by positive-pair stratum: globally novel pairs
                        vs pairs already realised elsewhere by the cutoff
                        (outside / inside the pre-training portfolio), and
                        ICT-involving vs non-ICT pairs
"""

from __future__ import annotations

import os

import re

import numpy as np
import pandas as pd

from r1_common import DOMAINS, GRAPHS, RES, SCORES, SEEDS, ICT_PREFIXES, named_pairs, log

SDIR = os.path.join(SCORES, "lodo")
MODELS = ["SPEC", "SPEC_STRUCT", "SEM", "MULTI11", "LODO", "LODO_STRUCT",
          "LODO_PP", "LODO_PP2", "LODO_NOICT",
          "SEM_TEXT", "SPEC_TEXT", "LODO_PP2_TEXT",          # CPC-title benchmarks (r1_text_benchmark.py)
          "LODO_PP2_STRUCT", "SPEC_STRUCT_T1", "LODO_PP2_STRUCT_T1",  # purged structure-only (r1_struct_purged.py)
          "IDRICH", "IDRICH_REG",                                     # identity-rich specialists (r1_idrich.py)
          "GBM_IDX", "GBM_IDXSEM", "GBM_RANK", "LODO_PP2_GBM",        # index-based learners (r1_gbm.py, r1_gbm_transfer.py)
          "LODO_NOICT2",                                              # broad ICT exclusion (r1_ict_broad.py)
          "SPEC_AUG", "LODO_PP2_AUG",                                 # augmented recipe (r1_aug.py)
          "SPEC_E400", "SPEC_E1200",                                  # specialist training budget (r1_spec_budget.py)
          "LODO_PLACEBO"]                                             # placebo purge (r1_placebo.py)
HEUR = ["CN", "AA", "Jaccard", "PA"]
COMPARISONS = [("LODO", "SPEC"), ("LODO_PP", "SPEC"), ("LODO_PP2", "SPEC"),
               ("LODO_NOICT", "SPEC"), ("MULTI11", "SPEC"), ("LODO_STRUCT", "SPEC_STRUCT"),
               ("LODO_PP2", "LODO"), ("LODO_PP", "LODO"), ("SPEC", "SEM"), ("LODO_PP2", "SEM"),
               ("LODO_PP2_TEXT", "SPEC_TEXT"), ("SPEC_TEXT", "SPEC"), ("SEM_TEXT", "SEM"),
               ("LODO_PP2_STRUCT", "SPEC_STRUCT"), ("LODO_PP2_STRUCT_T1", "SPEC_STRUCT_T1"),
               ("SPEC", "IDRICH"), ("SPEC", "IDRICH_REG"), ("SPEC", "GBM_IDX"), ("SPEC", "GBM_IDXSEM"),
               ("LODO_PP2", "GBM_IDX"), ("LODO_PP2", "GBM_IDXSEM"), ("LODO_NOICT2", "SPEC"),
               ("LODO_PP2_GBM", "GBM_RANK"), ("LODO_PP2", "LODO_PP2_GBM"),
               ("LODO_PP2_AUG", "SPEC_AUG"), ("SPEC_AUG", "GBM_IDX"), ("SPEC_AUG", "GBM_IDXSEM"),
               ("SPEC_AUG", "SPEC"), ("LODO_PP2_AUG", "GBM_IDX"), ("LODO_PP2_AUG", "LODO_PP2_GBM"),
               ("LODO_PP2_AUG", "LODO_PP2"), ("LODO_PP2_GBM", "GBM_IDX"), ("LODO_PP2_AUG", "GBM_IDXSEM"),
               ("LODO_PP2", "SPEC_E400"), ("LODO_PP2", "SPEC_E1200"), ("LODO_PP", "SPEC_E400"),
               ("LODO_PP", "SPEC_E1200"), ("SPEC_E400", "SPEC"), ("SPEC_E1200", "SPEC"),
               ("LODO_PLACEBO", "LODO"), ("LODO_PP", "LODO_PLACEBO"), ("LODO_PP2", "LODO_PLACEBO"),
               ("LODO_PLACEBO", "SPEC")]
MARGINS = [0.01, 0.02]
B = 1000
# broad ICT definition: WIPO technology fields 2-8 (Schmoch, 2008) at CPC class/subclass level
ICT_BROAD = ("G06", "G16", "G11", "G10L", "G09", "G08C", "H03", "H04", "H05K", "H01P", "H01Q", "H01L")
IF_GRAPHS = GRAPHS
_IDX_RE = re.compile(r"^[A-HY]\d{2}[A-Z](\d+)$")


def is_indexing(code: str) -> bool:
    """CPC 2000-series indexing main groups and Y-section tagging codes."""
    code = str(code)
    if code.startswith("Y"):
        return True
    m = _IDX_RE.match(code)
    return bool(m) and int(m.group(1)) >= 2000


def auc_fast(pos: np.ndarray, neg: np.ndarray) -> float:
    s = np.sort(neg)
    lo = np.searchsorted(s, pos, side="left")
    hi = np.searchsorted(s, pos, side="right")
    return float((lo + 0.5 * (hi - lo)).sum() / (len(pos) * len(neg)))


def boot_auc(pos: np.ndarray, neg: np.ndarray, wp: np.ndarray, wn: np.ndarray) -> np.ndarray:
    """AUC under multinomial bootstrap weights wp (B x n_pos), wn (B x n_neg)."""
    order = np.argsort(neg)
    s = neg[order]
    cw = np.cumsum(wn[:, order], axis=1)                     # B x m
    cw = np.c_[np.zeros((cw.shape[0], 1)), cw]
    lo = np.searchsorted(s, pos, side="left")
    hi = np.searchsorted(s, pos, side="right")
    below = cw[:, lo] + 0.5 * (cw[:, hi] - cw[:, lo])          # B x n
    return (wp * below).sum(1) / (wp.sum(1) * wn.sum(1))


def main():
    labs = list(DOMAINS)
    full_tr = named_pairs(os.path.join(GRAPHS, "full_cpc_hist_v2"), "train_edges")
    dom_tr = {lab: named_pairs(os.path.join(GRAPHS, f"dom_{lab}"), "train_edges") for lab in labs}

    summary, paired, strata, raw = [], [], [], []
    for lab in labs:
        pairs = np.load(os.path.join(SDIR, f"{lab}_pairs.npz"), allow_pickle=True)
        names = pairs["names"]
        pos_idx = pairs["pos"]
        pos_names = [(str(names[a]), str(names[b])) for a, b in pos_idx]
        pos_names = [(min(a, b), max(a, b)) for a, b in pos_names]
        others_tr = set().union(*[dom_tr[o] for o in labs if o != lab])
        in_portfolio = np.array([p in others_tr for p in pos_names])
        anywhere = np.array([p in full_tr for p in pos_names])
        stratum = np.where(in_portfolio, "realised_in_portfolio",
                           np.where(anywhere, "realised_outside_portfolio", "globally_novel"))
        ict_of = lambda arr: np.array([str(names[a]).startswith(ICT_PREFIXES) or
                                       str(names[b]).startswith(ICT_PREFIXES) for a, b in arr])
        ict = {"pos": ict_of(pairs["pos"]), "neg_rand": ict_of(pairs["neg_rand"]),
               "neg_deg": ict_of(pairs["neg_deg"])}
        ict2_of = lambda arr: np.array([str(names[a]).startswith(ICT_BROAD) or
                                        str(names[b]).startswith(ICT_BROAD) for a, b in arr])
        ict2 = {k: ict2_of(pairs[k]) for k in ("pos", "neg_rand", "neg_deg")}
        idx_node = np.array([is_indexing(n) for n in names])
        inv_of = lambda arr: ~(idx_node[arr[:, 0]] | idx_node[arr[:, 1]])       # both endpoints inventive codes
        inv = {k: inv_of(pairs[k]) for k in ("pos", "neg_rand", "neg_deg")}
        # positives with no co-occurrence at all in the validation window: strictly first in the test window
        ey = pd.read_csv(os.path.join(IF_GRAPHS, lab, "edges_yearly.csv"), dtype={"src": str, "dst": str})
        ev = ey[(ey["year"] >= 2013) & (ey["year"] <= 2015)]
        val_seen = set(zip(ev["src"], ev["dst"]))
        strict = np.array([p not in val_seen for p in pos_names])
        extra_strata = [("ict_broad_pair", ict2["pos"], ict2), ("non_ict_broad_pair", ~ict2["pos"], None),
                        ("inventive_pair", inv["pos"], inv), ("indexing_pair", ~inv["pos"], None),
                        ("strictly_new_in_test", strict, None), ("seen_in_validation", ~strict, None)]

        heur = np.load(os.path.join(SDIR, f"{lab}_HEUR.npz"))
        scores = {}                                   # model -> seed -> dict
        for m in MODELS:
            scores[m] = {}
            for seed in SEEDS:
                p = os.path.join(SDIR, f"{lab}_{m}_s{seed}.npz")
                if os.path.exists(p):
                    z = np.load(p)
                    scores[m][seed] = {k: z[k] for k in ("pos", "neg_rand", "neg_deg")}
        for h in HEUR:
            scores[h] = {-1: {k: heur[f"{h}_{k}"] for k in ("pos", "neg_rand", "neg_deg")}}

        for reg in ("rand", "deg"):
            nk = f"neg_{reg}"
            aucs = {m: {s: auc_fast(v["pos"], v[nk]) for s, v in sd.items()}
                    for m, sd in scores.items() if sd}
            spec = np.mean(list(aucs["SPEC"].values())) if "SPEC" in aucs else np.nan
            for m, d in aucs.items():
                vals = np.array(list(d.values()))
                raw += [{"seed": s_, "domain": lab, "model": m, "regime": reg, "auc": v_} for s_, v_ in d.items()]
                summary.append({"domain": lab, "regime": reg, "model": m,
                                "n_seeds": len(vals), "auc_mean": vals.mean(),
                                "auc_sd": vals.std(ddof=1) if len(vals) > 1 else np.nan,
                                "ratio_to_SPEC": vals.mean() / spec})
            # strata
            for m, sd in scores.items():
                if not sd:
                    continue
                for st in np.unique(stratum):
                    sel = stratum == st
                    v = [auc_fast(x["pos"][sel], x[nk]) for x in sd.values()]
                    strata.append({"domain": lab, "regime": reg, "model": m, "stratum": st,
                                   "n_pos": int(sel.sum()), "auc_mean": np.mean(v)})
                for name, selp, seln in (("ict_pair", ict["pos"], ict[nk]),
                                         ("non_ict_pair", ~ict["pos"], ~ict[nk])):
                    if selp.sum() < 20 or seln.sum() < 20:
                        continue
                    v = [auc_fast(x["pos"][selp], x[nk][seln]) for x in sd.values()]
                    strata.append({"domain": lab, "regime": reg, "model": m, "stratum": name,
                                   "n_pos": int(selp.sum()), "auc_mean": np.mean(v)})
                for name, selp, negsel in extra_strata:
                    # negatives are restricted in the same way where the stratum is defined on pairs
                    # (ICT, inventive); for complements and for strata defined on positives only
                    # (strictly new) all negatives are used
                    if name == "non_ict_broad_pair":
                        seln = ~ict2[nk]
                    elif name == "indexing_pair":
                        seln = ~inv[nk]
                    elif negsel is not None:
                        seln = negsel[nk]
                    else:
                        seln = np.ones(len(pairs[nk]), bool)
                    if selp.sum() < 20 or seln.sum() < 20:
                        continue
                    v = [auc_fast(x["pos"][selp], x[nk][seln]) for x in sd.values()]
                    strata.append({"domain": lab, "regime": reg, "model": m, "stratum": name,
                                   "n_pos": int(selp.sum()), "auc_mean": np.mean(v)})
            # paired bootstrap
            rng = np.random.default_rng(0)
            n_pos = len(pos_idx); n_neg = len(pairs[nk])
            wp = rng.multinomial(n_pos, np.full(n_pos, 1 / n_pos), size=B).astype(np.float64)
            wn = rng.multinomial(n_neg, np.full(n_neg, 1 / n_neg), size=B).astype(np.float64)
            boot_cache = {}
            rng_seed = np.random.default_rng(1)
            for a, b in COMPARISONS:
                if not scores.get(a) or not scores.get(b):
                    continue
                seeds = sorted(set(scores[a]) & set(scores[b])) or None
                if seeds is None:
                    continue
                deltas, das, dbs = [], [], []
                for s in seeds:
                    if (a, s) not in boot_cache:
                        boot_cache[(a, s)] = boot_auc(scores[a][s]["pos"], scores[a][s][nk], wp, wn)
                    if (b, s) not in boot_cache:
                        boot_cache[(b, s)] = boot_auc(scores[b][s]["pos"], scores[b][s][nk], wp, wn)
                    da, db = boot_cache[(a, s)], boot_cache[(b, s)]
                    das.append(da); dbs.append(db)
                    deltas.append(da - db)
                delta = np.mean(deltas, axis=0)                 # average over seeds per replicate
                point = np.mean([aucs[a][s] - aucs[b][s] for s in seeds])
                lo, hi = np.percentile(delta, [2.5, 97.5])
                # two-level interval: each replicate also redraws the trained models (seeds), independently
                # for the two models, so that initialisation variance enters the interval
                das, dbs = np.array(das), np.array(dbs)          # n_seeds x B
                k = len(seeds)
                ia = rng_seed.integers(0, k, size=(B, k)); ib = rng_seed.integers(0, k, size=(B, k))
                cols = np.arange(B)[:, None]
                delta2 = das[ia, cols].mean(1) - dbs[ib, cols].mean(1)
                lo2, hi2 = np.percentile(delta2, [2.5, 97.5])
                row = {"domain": lab, "regime": reg, "model": a, "reference": b,
                       "n_seeds": len(seeds), "delta_auc": point, "ci_low": lo, "ci_high": hi,
                       "p_two_sided": float(2 * min((delta <= 0).mean(), (delta >= 0).mean())),
                       "ci_low_seed": lo2, "ci_high_seed": hi2}
                for mg in MARGINS:
                    row[f"non_inferior_{mg}"] = bool(lo > -mg)
                    row[f"non_inferior_seed_{mg}"] = bool(lo2 > -mg)
                paired.append(row)
        log(f"{lab}: analysed")

    # seed-level AUCs of every model, rebuilt from the score files
    pd.DataFrame(raw).to_csv(os.path.join(RES, "lodo_r1_raw.csv"), index=False, encoding="utf-8-sig")
    S = pd.DataFrame(summary)
    S.to_csv(os.path.join(RES, "lodo_r1_summary.csv"), index=False, encoding="utf-8-sig")
    pooled = (S.groupby(["regime", "model"])
              .agg(auc_mean=("auc_mean", "mean"), ratio_mean=("ratio_to_SPEC", "mean"),
                   ratio_min=("ratio_to_SPEC", "min"), ratio_max=("ratio_to_SPEC", "max"),
                   n_domains=("domain", "count")).reset_index())
    pooled.to_csv(os.path.join(RES, "lodo_r1_pooled.csv"), index=False, encoding="utf-8-sig")
    P = pd.DataFrame(paired)
    P.to_csv(os.path.join(RES, "lodo_r1_paired.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(strata).to_csv(os.path.join(RES, "lodo_r1_strata.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(pooled.round(4).to_string(index=False))
    if len(P):
        agg = (P.groupby(["regime", "model", "reference"])
               .agg(mean_delta=("delta_auc", "mean"),
                    n_non_inferior_0_01=("non_inferior_0.01", "sum"),
                    n_non_inferior_0_02=("non_inferior_0.02", "sum"),
                    n_noninf_seed_0_01=("non_inferior_seed_0.01", "sum"),
                    n_noninf_seed_0_02=("non_inferior_seed_0.02", "sum"),
                    n_domains=("domain", "count")).reset_index())
        print(agg.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
