# -*- coding: utf-8 -*-
"""Figures for the TFSC revision, in the style of the first-version figures
(Arial, no in-figure titles, muted palette, 300 dpi).

fig3_r1_domains.png     domain transfer under target-purged pre-training
fig7_r1_prospective.png pseudo-prospective hold-out: sampled discrimination
                        by regime, and full-candidate precision / lift vs K
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
from make_paper_figs import C, DOM_EN, style, panel, bars, save, FIG  # noqa: E402
from make_paper_figs import RES as RES0, EB  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))                  # repository root
RES1 = os.path.join(ROOT, "output", "results_r1")
C = dict(C, pp="#e07b39", pp2="#7a1f2b", ctrl="#8a8f98")


def fig3():
    S = pd.read_csv(os.path.join(RES1, "lodo_r1_summary.csv"))
    piv = {reg: S[S.regime == reg].pivot(index="domain", columns="model", values="auc_mean")
           for reg in ("rand", "deg")}
    sd = {reg: S[S.regime == reg].pivot(index="domain", columns="model", values="auc_sd")
          for reg in ("rand", "deg")}
    order = piv["rand"]["SPEC"].sort_values(ascending=False).index.tolist()
    fig = plt.figure(figsize=(7.5, 6.2))
    gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.38)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, :2])
    ax_c = fig.add_subplot(gs[1, 2])
    cols = [("SPEC", C["spec"]), ("MULTI11", C["single"]), ("LODO", C["zero"]),
            ("LODO_PP", C["pp"]), ("LODO_PP2", C["pp2"])]
    for ax, reg, letter in [(ax_a, "rand", "a"), (ax_b, "deg", "b")]:
        p = piv[reg].loc[order]; e = sd[reg].loc[order]
        best_h = p[["CN", "AA", "Jaccard", "PA"]].max(axis=1).values
        x = np.arange(len(order)); w = 0.14
        bars(ax, x - 2.5 * w, p["SPEC"].values, w, C["spec"], yerr=e["SPEC"].values)
        bars(ax, x - 1.5 * w, best_h, w, C["heur"])
        for k, (m, col) in enumerate(cols[1:]):
            if m in p:
                bars(ax, x + (k - 0.5) * w, p[m].values, w, col, yerr=e[m].values)
        ax.set_xticks(x)
        ax.set_xticklabels([DOM_EN[d] for d in order], rotation=30, ha="right")
        ax.set_ylim(0.5, 1.0); ax.set_ylabel("Test AUC")
        ax.set_xlim(-0.6, len(order) - 0.4)
        style(ax); panel(ax, letter, dx=-0.055)
    ax = ax_c
    for d in order:
        ax.plot([0, 1], [piv["rand"].loc[d, "CN"], piv["deg"].loc[d, "CN"]], color=C["heur"],
                lw=0.9, alpha=0.75, marker="o", ms=2.4, markeredgecolor="white", markeredgewidth=0.3)
    lr, ld = piv["rand"]["LODO_PP2"].mean(), piv["deg"]["LODO_PP2"].mean()
    ax.plot([0, 1], [lr, ld], color=C["pp2"], lw=2.4, marker="o", ms=5,
            markeredgecolor="white", markeredgewidth=0.6, zorder=5)
    ax.text(1.03, ld, "purged\ntransfer", fontsize=6.6, color=C["pp2"], va="center", fontweight="bold")
    ax.text(1.03, ld - 0.135, "common\nneighbours", fontsize=6.6, color="#5b8db0", va="center")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["random\nneg.", "degree-\nmatched"])
    ax.set_xlim(-0.2, 1.75); ax.set_ylim(0.5, 1.0)
    style(ax); panel(ax, "c", dx=-0.26)
    handles = [mpatches.Patch(fc=C["spec"], ec="none", label="Specialist"),
               mpatches.Patch(fc=C["heur"], ec="none", label="Best heuristic"),
               mpatches.Patch(fc=C["single"], ec="none", label="Joint (11 domains)"),
               mpatches.Patch(fc=C["zero"], ec="none", label="Held-out, as built"),
               mpatches.Patch(fc=C["pp"], ec="none", label="Held-out, patent purge"),
               mpatches.Patch(fc=C["pp2"], ec="none", label="Held-out, patent + pair purge")]
    fig.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.03), frameon=False)
    save(fig, "fig3_r1_domains.png")


def fig7():
    s = pd.read_csv(os.path.join(RES1, "prospective_r2_sampled.csv"))
    L = pd.read_csv(os.path.join(RES1, "prospective_r1_lift_curves.csv"))
    meta = pd.read_json(os.path.join(RES1, "prospective_r2_meta.json"), typ="series")
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2),
                             gridspec_kw={"width_ratios": [1.35, 2], "wspace": 0.38})
    ax = axes[0]
    names = [("CN", "Common\nneighbours", C["heur"]), ("AA", "Adamic-\nAdar", "#5b8db0"),
             ("STRUCT", "Structural\nrecipe", C["single"]), ("BOTH", "Main\nrecipe", C["pp2"]),
             ("TRANSFER", "Portfolio\nmodel", C["pp"])]
    names = [n_ for n_ in names if (s.model == n_[0]).any()]
    x = np.arange(len(names)); w = 0.36
    for i, (m, lab, col) in enumerate(names):
        for j, reg in enumerate(("rand", "deg")):
            v = s[(s.model == m) & (s.regime == reg)]["auc"]
            bars(ax, x[i] + (j - 0.5) * w, v.mean(), w, col if reg == "deg" else "#d9dde3",
                 yerr=v.std() if len(v) > 1 else None)
    ax.set_xticks(x); ax.set_xticklabels([n[1] for n in names], fontsize=6.2)
    ax.set_ylim(0.4, 1.0); ax.set_ylabel("AUC, 2021-23 positives vs sampled negatives")
    ax.text(0.02, 0.97, "light: random negatives\ndark: degree-matched", transform=ax.transAxes,
            fontsize=6.4, va="top", color="#374151")
    style(ax); panel(ax, "a", dx=-0.2)

    ax = axes[1]
    L = L[L.horizon == "test_window"].copy()
    L["family"] = L["scorer"].str.replace(r"_s\d+", "", regex=True)
    agg = L.groupby(["family", "K"])["precision"].mean().reset_index()
    for fam, col, lab, ls in [("CN", C["heur"], "Common neighbours", "-"),
                              ("AA", "#5b8db0", "Adamic-Adar", "-"),
                              ("PA", "#b7c4cf", "Preferential attachment", "-"),
                              ("STRUCT", C["single"], "Structural recipe", "-"),
                              ("BOTH", C["pp2"], "Main recipe (degree-matched training)", "-"),
                              ("TRANSFER", C["pp"], "Portfolio model (domain networks)", "-"),
                              ("BOTH_T1", "#8b5a2b", "Main recipe (random-negative training)", "--")]:
        a = agg[agg.family == fam]
        if len(a):
            ax.plot(a["K"], a["precision"], color=col, lw=1.4, label=lab, ls=ls)
    ax.axhline(float(meta["base_rate"]), color="#9ca3af", lw=0.9, ls=":", label="Base rate")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(f"Top-K candidates (of {float(meta['n_candidates'])/1e6:.1f}M candidate pairs)")
    ax.set_ylabel("Precision (realised 2021-23)")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(which="both", color="#e5e7eb", lw=0.5, ls=(0, (2, 2)))
    ax.set_ylim(top=0.9)
    ax.legend(frameon=False, fontsize=5.9, loc="upper center", ncol=2, columnspacing=0.8, handlelength=1.6)
    panel(ax, "b", dx=-0.13)
    fig.tight_layout()
    save(fig, "fig7_r1_prospective.png")


def fig4():
    """Era experiment: both recipes under both negative regimes (r1_era.py)."""
    d = pd.read_csv(os.path.join(RES1, "era_r1_raw.csv"))
    d = d[d.task == "modern"]
    g = d.groupby(["recipe", "regime", "train_cut"])["auc"].agg(["mean", "std"]).reset_index()
    edges = d.groupby("train_cut")["n_train_edges"].first()
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.9), gridspec_kw={"width_ratios": [1.5, 1, 1], "wspace": 0.42})
    ax = axes[0]
    series = [("BOTH", "deg", C["pp2"], "-", "Main recipe, degree-matched"),
              ("BOTH", "rand", C["pp2"], "--", "Main recipe, random"),
              ("STRUCT", "rand", C["single"], "--", "Structural recipe, random"),
              ("STRUCT", "deg", C["single"], "-", "Structural recipe, degree-matched")]
    for rec, reg, col, ls, lab in series:
        a = g[(g.recipe == rec) & (g.regime == reg)].sort_values("train_cut")
        if len(a):
            ax.errorbar(a["train_cut"], a["mean"], yerr=a["std"], color=col, ls=ls, lw=1.3, marker="o", ms=3,
                        capsize=2, elinewidth=0.8, label=lab)
    ax.set_xlabel("Pre-training cutoff"); ax.set_ylabel("AUC on 2016-18 pairs (2012 network)")
    ax.set_ylim(0.55, 1.0); ax.set_xticks(sorted(d.train_cut.unique()))
    ax.tick_params(axis="x", labelsize=6.5)
    ax.legend(frameon=False, fontsize=5.6, loc="center left", bbox_to_anchor=(0.0, 0.47))
    style(ax); panel(ax, "a", dx=-0.16)
    ax = axes[1]
    a = g[(g.recipe == "BOTH") & (g.regime == "deg")].sort_values("train_cut")
    ax.errorbar(edges.loc[a["train_cut"]].values / 1e6, a["mean"], yerr=a["std"], color=C["pp2"], lw=1.3,
                marker="o", ms=3, capsize=2, elinewidth=0.8)
    ax.set_xlabel("Training edges (millions)"); ax.set_ylabel("AUC, degree-matched")
    lo = float(a["mean"].min()); ax.set_ylim(min(0.80, lo - 0.03), 0.95)
    style(ax); panel(ax, "b", dx=-0.3)
    ax = axes[2]
    b = d[(d.recipe == "BOTH") & (d.regime == "deg")]
    ax.scatter(b["train_cut"], b["auc"], s=9, color=C["pp2"], alpha=0.75, edgecolor="white", linewidth=0.3)
    ax.plot(a["train_cut"], a["mean"], color=C["pp2"], lw=1.0)
    ax.set_xlabel("Pre-training cutoff"); ax.set_ylabel("AUC, degree-matched (seeds)")
    ax.set_ylim(min(0.80, lo - 0.03), 0.95); ax.set_xticks([1980, 1990, 2000, 2012])
    style(ax); panel(ax, "c", dx=-0.3)
    fig.tight_layout()
    save(fig, "fig4_r1_era.png")


def fig6():
    """Boundaries figure with the extended control set and the purged transfer ratio."""
    RES0 = os.path.join(ROOT, "output", "results")
    off = pd.read_csv(os.path.join(RES0, "ntn_office_transfer.csv")).set_index("office")
    oa = pd.read_csv(os.path.join(RES0, "openalex_transfer.csv"), index_col=0)
    e3 = pd.read_csv(os.path.join(RES0, "e3_granularity.csv"))
    cpath = os.path.join(RES1, "controls_r1.csv")
    ctrl = pd.read_csv(cpath if os.path.exists(cpath) else os.path.join(RES0, "control_nonknowledge.csv")).set_index("network")
    S = pd.read_csv(os.path.join(RES1, "lodo_r1_summary.csv"))
    pp2 = S[(S.regime == "rand") & (S.model == "LODO_PP2")]["ratio_to_SPEC"]
    # like-for-like with the other targets of panel c: structural recipe (random training negatives)
    # carried to the held-out domains under the patent and pair purge
    pr = S[S.regime == "rand"].pivot(index="domain", columns="model", values="auc_mean")
    if "LODO_PP2_STRUCT_T1" in pr and "SPEC_STRUCT_T1" in pr and pr["LODO_PP2_STRUCT_T1"].notna().all():
        pp2 = pr["LODO_PP2_STRUCT_T1"] / pr["SPEC_STRUCT_T1"]
    fig = plt.figure(figsize=(7.5, 6.4))
    gs = fig.add_gridspec(2, 2, hspace=0.6, wspace=0.30)
    ax = fig.add_subplot(gs[0, 0])
    o = off.reindex(["US", "CN", "KR", "WO"]).dropna(how="all")
    x = np.arange(len(o)); w = 0.19
    bars(ax, x - 1.5 * w, o["SPEC_AUC"], w, C["spec"], label="Office specialist")
    bars(ax, x - 0.5 * w, o[["CN", "AA"]].max(axis=1), w, C["heur"], label="Best heuristic")
    bars(ax, x + 0.5 * w, o["GFM_AUC"], w, C["single"], yerr=o["GFM_sd"], label="US-trained model")
    bars(ax, x + 1.5 * w, o["GFM_noH04_AUC"], w, C["noh04"], label="US-trained, H04 excluded")
    ax.set_xticks(x); ax.set_xticklabels(["US", "China", "Korea", "PCT"], fontsize=8)
    ax.set_xlabel("Filing office (exploratory)"); ax.set_ylim(0.5, 1.0); ax.set_ylabel("Test AUC (IPC networks)")
    style(ax); ax.legend(frameon=False, fontsize=6, loc="upper right", ncol=1, handlelength=1.2); panel(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    pspec = oa.loc["patent_specialist_AUC", "mean"] if "patent_specialist_AUC" in oa.index else 0.9307
    vals = [oa.loc["patent_to_science_AUC", "mean"], oa.loc["science_specialist_AUC", "mean"],
            oa.loc["science_to_patent_AUC", "mean"], pspec]
    sds = [oa.loc["patent_to_science_AUC", "sd"], oa.loc["science_specialist_AUC", "sd"],
           oa.loc["science_to_patent_AUC", "sd"], np.nan]
    names = ["Patents\nto science", "Science\nspecialist", "Science\nto patents", "Patent\nspecialist"]
    bars(ax, range(4), vals, 0.52, [C["sci"], C["spec"], C["zero"], C["spec"]], yerr=sds)
    ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=7); ax.set_ylim(0.5, 1.0); ax.set_ylabel("Test AUC")
    style(ax); panel(ax, "b")

    ax = fig.add_subplot(gs[1, :])
    cn_ratio = off.loc["CN", "GFM_noH04_AUC"] / off.loc["CN", "SPEC_AUC"]
    labels = ["Held-out domains\n(pat.+pair purge)", "Subclass\nresolution", "Science\n(OpenAlex)",
              "Foreign office\n(China)"]
    vals = [pp2.mean(), e3["GFM_maingroup_to_subclass_AUC"].iloc[0] / e3["subclass_specialist_AUC"].iloc[0],
            oa.loc["patent_to_science_AUC", "mean"] / oa.loc["science_specialist_AUC", "mean"], cn_ratio]
    errs = [pp2.std(), np.nan, np.nan, np.nan]
    grad = ["#2f7d5e", "#4f8d6a", "#7d9d6d", "#c98a3d"]
    ctrl_names = {"mathoverflow": "Q&A\n(MathOverflow)", "collegemsg": "Messaging\n(CollegeMsg)",
                  "email_eu": "E-mail\n(Eu-core)", "askubuntu": "Q&A\n(AskUbuntu)", "superuser": "Q&A\n(SuperUser)"}
    for n in ["email_eu", "mathoverflow", "askubuntu", "superuser", "collegemsg"]:
        if n in ctrl.index:
            labels.append(ctrl_names[n]); vals.append(ctrl.loc[n, "transfer_ratio"])
            errs.append(ctrl.loc[n, "ratio_sd"]); grad.append("#c0394b")
    x = np.arange(len(vals))
    bars(ax, x, vals, 0.55, grad, yerr=errs)
    for i, v in enumerate(vals):
        e = errs[i] if not (errs[i] is None or np.isnan(errs[i])) else 0.0
        ax.text(i, v + e + 0.015, f"{v:.2f}", ha="center", fontsize=7.2, color="#374151", fontweight="bold",
                zorder=6, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.9))
    ax.axhline(1.0, color="#4b5563", lw=1.0, ls="--", zorder=4)
    ax.text(len(vals) - 0.55, 1.105, "specialist parity", fontsize=7, ha="right", color="#4b5563")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylim(0.5, 1.15); ax.set_ylabel("Transfer ratio\n(transferred / specialist)")
    style(ax); panel(ax, "c", dx=-0.055)
    save(fig, "fig6_r1_boundaries.png")


def fig5():
    """Saturation and resolution (results of the first version), relabelled for the revision."""
    e4 = pd.read_csv(os.path.join(RES0, "e4r2_summary.csv"))
    e3 = pd.read_csv(os.path.join(RES0, "e3_granularity.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2), gridspec_kw={"width_ratios": [3, 2], "wspace": 0.33})
    ax = axes[0]
    lbl = {"desc": "by patent volume", "perm1": "random order 1", "perm2": "random order 2"}
    cols = {"desc": C["single"], "perm1": C["gold"], "perm2": C["sci"]}
    full = e4[e4["k"] == 9]["mean_domain_AUC"].mean()
    ax.axhline(full, color="#9ca3af", lw=0.9, ls="--", zorder=1)
    ax.text(9.15, full, "full corpus", fontsize=6.6, color="#6b7280", va="center")
    for oname, s in e4.groupby("order"):
        s = s.sort_values("k")
        ax.errorbar(s["k"], s["mean_domain_AUC"], yerr=s["sd"], marker="o", ms=4, lw=1.3, color=cols[oname],
                    label=lbl[oname], markeredgecolor="white", markeredgewidth=0.5, **EB)
    ax.set_xlabel("CPC sections in pre-training corpus")
    ax.set_ylabel("Mean AUC of the pre-trained model\n(11 domains, no retraining)")
    ax.set_xticks(range(1, 10))
    style(ax)
    ax.legend(frameon=False, loc="lower right")
    panel(ax, "a")
    ax = axes[1]
    vals = [e3["GFM_maingroup_to_subclass_AUC"].iloc[0], e3["subclass_specialist_AUC"].iloc[0],
            e3["subclass_to_maingroup_AUC"].iloc[0]]
    names = ["Main-group\nto subclass\n(transferred)", "Subclass\nspecialist",
             "Subclass to\nmain-group\n(transferred)"]
    bars(ax, range(3), vals, 0.52, [C["zero"], C["spec"], C["noh04"]])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=7, color="#374151")
    ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=7)
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("Test AUC")
    style(ax)
    panel(ax, "b")
    fig.tight_layout()
    save(fig, "fig5_r1_saturation.png")


if __name__ == "__main__":
    fig3(); fig6(); fig5()
    for fn in (fig4, fig7):
        try:
            fn()
        except FileNotFoundError as e:
            print(fn.__name__, "skipped:", e)
