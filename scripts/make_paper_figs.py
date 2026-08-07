# -*- coding: utf-8 -*-
"""Reproduce the main figures of the paper."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "output", "results")
FIG = os.path.join(ROOT, "output", "figures", "paper")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 8.5, "axes.labelsize": 9, "axes.labelcolor": "#1f2937",
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.color": "#374151", "ytick.color": "#374151",
    "legend.fontsize": 7.5, "axes.linewidth": 0.8,
    "axes.edgecolor": "#4b5563", "text.color": "#1f2937",
    "figure.facecolor": "white", "axes.facecolor": "white"})

C = {"spec": "#9aa0a6", "heur": "#8fbcd4", "single": "#2563a8",
     "zero": "#c0394b", "noh04": "#6f5b9e", "sci": "#2f7d5e",
     "gold": "#c98a3d", "slate": "#64748b", "dark": "#334155"}

DOM_EN = {"": "Semicond.", "": "Polymers",
          "": "Displays", "": "Biopharma",
          "": "Genetics", "": "Drilling",
          "": "WiredComm", "": "Optics",
          "": "MedDevices", "": "Batteries",
          "": "Computing"}

EK = dict(lw=0.7, capsize=2, capthick=0.7, ecolor="#374151")
EB = dict(elinewidth=0.7, capsize=2, capthick=0.7, ecolor="#374151")


def style(ax, ygrid=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.7)
    if ygrid:
        ax.grid(axis="y", color="#d1d5db", lw=0.6, ls=(0, (2, 2)),
                alpha=0.8)
        ax.grid(axis="x", visible=False)


def panel(ax, letter, dx=-0.12, dy=1.12):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="top", color="#111827")


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=300, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print("saved", name)


def bars(ax, x, h, w, color, yerr=None, label=None):
    ax.bar(x, h, w, color=color, edgecolor="white", linewidth=0.6,
           yerr=yerr, error_kw=EK, label=label, zorder=3)


def fig1():
    fig = plt.figure(figsize=(8.6, 3.9))

    ax = fig.add_axes([0.02, 0.04, 0.45, 0.90])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    panel(ax, "a", dx=0.0, dy=1.02)

    def box(x, y, w, h, text, fc="#f3f7fb", ec="#7d97ad", bold=False):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.14,rounding_size=0.18",
            fc=fc, ec=ec, lw=1.0))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=7.3, color="#1f2937",
                fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=1.1,
                                    color="#54708a", shrinkA=2,
                                    shrinkB=2, mutation_scale=11))

    box(0.2, 7.7, 4.3, 1.7, "8.36M US patents\n1976-2023")
    box(5.5, 7.7, 4.3, 1.7, "10,488 CPC\nmain groups")
    box(0.2, 4.5, 9.6, 1.7,
        "Yearly co-classification network\n2.2M unique class pairs",
        fc="#e8eff7", bold=True)
    box(0.2, 1.1, 4.5, 1.9,
        "Identity-free encoder\nstructural roles only,\nno class labels")
    box(5.3, 1.1, 4.5, 1.9,
        "Temporal rollback\ntrain up to cutoff,\npredict first-time pairs")
    arrow(2.35, 7.6, 3.6, 6.35); arrow(7.65, 7.6, 6.4, 6.35)
    arrow(2.45, 4.4, 2.45, 3.15); arrow(7.55, 4.4, 7.55, 3.15)

    ax2 = fig.add_axes([0.51, 0.04, 0.48, 0.90])
    ax2.set_xlim(-1.5, 1.72); ax2.set_ylim(-1.32, 1.32)
    ax2.axis("off"); ax2.set_aspect("equal")
    panel(ax2, "b", dx=0.0, dy=1.02)
    for r_ring in (0.72, 1.0):
        ax2.add_patch(mpatches.Circle((0, 0), r_ring, fc="none",
                                      ec="#e2e8f0", lw=0.7))
    ax2.add_patch(mpatches.Circle((0, 0), 0.37, fc=C["single"],
                                  ec="white", lw=1.4, zorder=3))
    ax2.text(0, 0, "one\npre-trained\nmodel", color="white", ha="center",
             va="center", fontsize=7.2, fontweight="bold", zorder=4)
    axes5 = [
        ("unseen\ndomains", "= specialist", 90, True),
        ("four decades\n(1980-2018)", "invariant", 162, True),
        ("granularity &\ntaxonomy (IPC)", "transfers", 234, True),
        ("science\n(OpenAlex)", "97% of specialist", 306, True),
        ("jurisdictions &\nsocial networks", "attenuates / breaks", 18,
         False),
    ]
    for name, verdict, deg, ok in axes5:
        th = np.radians(deg)
        x, y = np.cos(th), np.sin(th)
        col = C["sci"] if ok else C["zero"]
        ax2.annotate("", xy=(x * 0.60, y * 0.60),
                     xytext=(x * 0.40, y * 0.40),
                     arrowprops=dict(arrowstyle="-|>", lw=1.5, color=col,
                                     mutation_scale=12))
        r = 1.12 if deg == 18 else 0.97
        ax2.text(x * r, y * r + 0.08, name, ha="center", va="center",
                 fontsize=7.0, fontweight="bold", color="#1f2937")
        ax2.text(x * r, y * r - 0.13, verdict, ha="center", va="center",
                 fontsize=6.5, style="italic", color=col)
    save(fig, "fig1_concept.png")


def fig2():
    a = pd.read_csv(f"{RES}/e1r3_summary.csv")
    h = pd.read_csv(f"{RES}/e1r3_heuristics.csv")
    fig = plt.figure(figsize=(7.5, 6.0))
    gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.38)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, :2])
    ax_c = fig.add_subplot(gs[1, 2])
    order = (a[a["regime"] == "rand"].sort_values("SPEC_mean",
                                                  ascending=False)
             ["domain"].tolist())
    for ax, regime, letter in [(ax_a, "rand", "a"), (ax_b, "deg", "b")]:
        s = a[a["regime"] == regime].copy()
        s["dom"] = s["domain"].map(DOM_EN)
        s = s.set_index("domain").loc[order].reset_index()
        hh = h.set_index("domain").loc[s["domain"]]
        best_h = hh[[f"{regime}_{c}" for c in
                     ["CN", "AA", "Jaccard", "PA"]]].max(axis=1).values
        x = np.arange(len(s)); w = 0.2
        bars(ax, x - 1.5 * w, s["SPEC_mean"], w, C["spec"])
        bars(ax, x - 0.5 * w, best_h, w, C["heur"])
        bars(ax, x + 0.5 * w, s["MULTI11_mean"], w, C["single"],
             yerr=s["MULTI11_std"])
        bars(ax, x + 1.5 * w, s["LODO_mean"], w, C["zero"],
             yerr=s["LODO_std"])
        ax.set_xticks(x)
        ax.set_xticklabels(s["dom"], rotation=30, ha="right")
        ax.set_ylim(0.5, 1.0)
        ax.set_ylabel("Test AUC")
        ax.set_xlim(-0.6, len(s) - 0.4)
        style(ax)
        panel(ax, letter, dx=-0.055)
    ax = ax_c
    for _, row in h.iterrows():
        ax.plot([0, 1], [row["rand_CN"], row["deg_CN"]], color=C["heur"],
                lw=0.9, alpha=0.75, marker="o", ms=2.4,
                markeredgecolor="white", markeredgewidth=0.3)
    lr = a[a["regime"] == "rand"]["LODO_mean"].mean()
    ld = a[a["regime"] == "deg"]["LODO_mean"].mean()
    ax.plot([0, 1], [lr, ld], color=C["zero"], lw=2.4, marker="o", ms=5,
            markeredgecolor="white", markeredgewidth=0.6, zorder=5)
    ax.text(1.03, ld, "zero-shot\nmodel", fontsize=6.6, color=C["zero"],
            va="center", fontweight="bold")
    ax.text(1.03, ld - 0.135, "common\nneighbours", fontsize=6.6,
            color="#5b8db0", va="center")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["random\nneg.", "degree-\nmatched"])
    ax.set_xlim(-0.2, 1.75); ax.set_ylim(0.5, 1.0)
    style(ax)
    panel(ax, "c", dx=-0.26)
    handles = [mpatches.Patch(fc=C["spec"], ec="none", label="Specialist"),
               mpatches.Patch(fc=C["heur"], ec="none",
                              label="Best heuristic"),
               mpatches.Patch(fc=C["single"], ec="none",
                              label="Single model"),
               mpatches.Patch(fc=C["zero"], ec="none",
                              label="Zero-shot (unseen)")]
    fig.legend(handles=handles, ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, -0.015), frameon=False)
    save(fig, "fig2_universality.png")


def fig3():
    e2 = pd.read_csv(f"{RES}/e2r2_summary.csv")
    raw = pd.read_csv(f"{RES}/e2r2_raw.csv")
    fig = plt.figure(figsize=(7.5, 5.4))
    gs = fig.add_gridspec(2, 2, hspace=0.50, wspace=0.32)
    ax = fig.add_subplot(gs[0, :])
    for rec, col, mk, lab in [("STRUCT", C["single"], "o", "Structural"),
                              ("BOTH", C["zero"], "s",
                               "Structural + semantic")]:
        s = e2[e2["recipe"] == rec].sort_values("train_cut")
        ax.errorbar(s["train_cut"], s["modern_AUC"],
                    yerr=s["modern_AUC_sd"], marker=mk, ms=4.5, lw=1.4,
                    color=col, label=lab, markeredgecolor="white",
                    markeredgewidth=0.6, **EB)
    ax.axhspan(0.9140 - 0.0009, 0.9167 + 0.0024, color="#eef2f7",
               zorder=0)
    ax.set_xlabel("Pre-training cutoff year")
    ax.set_ylabel("AUC, 2013-18 new pairs")
    ax.set_ylim(0.86, 0.95)
    style(ax)
    ax.legend(frameon=False, loc="lower right", ncol=2)
    panel(ax, "a", dx=-0.06)

    ax = fig.add_subplot(gs[1, 0])
    edges_by_cut = {1980: 253828, 1985: 386918, 1990: 540532,
                    1995: 720747, 2000: 909496, 2005: 1117473,
                    2012: 1496469}
    s = e2[e2["recipe"] == "STRUCT"].sort_values("train_cut")
    ax.errorbar([edges_by_cut[c] / 1e6 for c in s["train_cut"]],
                s["modern_AUC"], yerr=s["modern_AUC_sd"], marker="o",
                ms=4.5, lw=1.4, color=C["single"],
                markeredgecolor="white", markeredgewidth=0.6, **EB)
    for c, va, dy in [(1980, "top", -9), (2012, "bottom", 8)]:
        row = s[s["train_cut"] == c]
        ax.annotate(str(c), (edges_by_cut[c] / 1e6,
                             row["modern_AUC"].iloc[0]),
                    textcoords="offset points", xytext=(0, dy),
                    ha="center", fontsize=7, color="#4b5563")
    ax.set_xlabel("Training edges (millions)")
    ax.set_ylabel("AUC, 2013-18 new pairs")
    ax.set_ylim(0.86, 0.95)
    style(ax)
    panel(ax, "b")

    ax = fig.add_subplot(gs[1, 1])
    st = raw[raw["recipe"] == "STRUCT"]
    cuts = sorted(st["train_cut"].unique())
    rng = np.random.default_rng(0)
    for i, cut in enumerate(cuts):
        v = st[st["train_cut"] == cut]["modern_AUC"]
        jit = rng.uniform(-0.12, 0.12, len(v))
        ax.scatter(np.full(len(v), i) + jit, v, s=14, color=C["single"],
                   alpha=0.75, edgecolors="white", linewidths=0.4,
                   zorder=3)
    ax.set_xticks(range(len(cuts)))
    ax.set_xticklabels(cuts, rotation=45)
    ax.set_xlabel("Pre-training cutoff")
    ax.set_ylim(0.86, 0.95)
    style(ax)
    panel(ax, "c")
    save(fig, "fig3_era.png")


def fig4():
    e4 = pd.read_csv(f"{RES}/e4r2_summary.csv")
    e3 = pd.read_csv(f"{RES}/e3_granularity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2),
                             gridspec_kw={"width_ratios": [3, 2],
                                          "wspace": 0.33})
    ax = axes[0]
    lbl = {"desc": "by patent volume", "perm1": "random order 1",
           "perm2": "random order 2"}
    cols = {"desc": C["single"], "perm1": C["gold"], "perm2": C["sci"]}
    full = e4[e4["k"] == 9]["mean_domain_AUC"].mean()
    ax.axhline(full, color="#9ca3af", lw=0.9, ls="--", zorder=1)
    ax.text(9.15, full, "full corpus", fontsize=6.6, color="#6b7280",
            va="center")
    for oname, s in e4.groupby("order"):
        s = s.sort_values("k")
        ax.errorbar(s["k"], s["mean_domain_AUC"], yerr=s["sd"],
                    marker="o", ms=4, lw=1.3, color=cols[oname],
                    label=lbl[oname], markeredgecolor="white",
                    markeredgewidth=0.5, **EB)
    ax.set_xlabel("CPC sections in pre-training corpus")
    ax.set_ylabel("Mean zero-shot AUC (11 domains)")
    ax.set_xticks(range(1, 10))
    style(ax)
    ax.legend(frameon=False, loc="lower right")
    panel(ax, "a")

    ax = axes[1]
    vals = [e3["GFM_maingroup_to_subclass_AUC"].iloc[0],
            e3["subclass_specialist_AUC"].iloc[0],
            e3["subclass_to_maingroup_AUC"].iloc[0]]
    names = ["Main-group\nto subclass\n(zero-shot)", "Subclass\nspecialist",
             "Subclass to\nmain-group\n(zero-shot)"]
    bars(ax, range(3), vals, 0.52, [C["zero"], C["spec"], C["noh04"]])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=7,
                color="#374151")
    ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=7)
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("Test AUC")
    style(ax)
    panel(ax, "b")
    fig.tight_layout()
    save(fig, "fig4_lowdim.png")


def fig5():
    off = pd.read_csv(f"{RES}/ntn_office_transfer.csv")
    oa = pd.read_csv(f"{RES}/openalex_transfer.csv", index_col=0)
    ctrl = pd.read_csv(f"{RES}/control_nonknowledge.csv")
    fig = plt.figure(figsize=(7.5, 6.2))
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.30)
    ax = fig.add_subplot(gs[0, 0])
    off = off.set_index("office").reindex(["US", "CN", "KR", "WO"]).dropna(
        how="all")
    x = np.arange(len(off)); w = 0.19
    bars(ax, x - 1.5 * w, off["SPEC_AUC"], w, C["spec"],
         label="Office specialist")
    bars(ax, x - 0.5 * w, off[["CN", "AA"]].max(axis=1), w, C["heur"],
         label="Best heuristic")
    bars(ax, x + 0.5 * w, off["GFM_AUC"], w, C["single"],
         yerr=off["GFM_sd"], label="US-trained model")
    bars(ax, x + 1.5 * w, off["GFM_noH04_AUC"], w, C["noh04"],
         label="US-trained, domain excl.")
    ax.set_xticks(x)
    ax.set_xticklabels(["US", "China", "Korea", "PCT"], fontsize=8)
    ax.set_xlabel("Filing office")
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("Test AUC (IPC networks)")
    style(ax)
    ax.legend(frameon=False, fontsize=6, loc="upper right", ncol=1,
              handlelength=1.2)
    panel(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    vals = [oa.loc["patent_to_science_AUC", "mean"],
            oa.loc["science_specialist_AUC", "mean"],
            oa.loc["science_to_patent_AUC", "mean"], 0.9307]
    sds = [oa.loc["patent_to_science_AUC", "sd"],
           oa.loc["science_specialist_AUC", "sd"],
           oa.loc["science_to_patent_AUC", "sd"], np.nan]
    names = ["Patents\nto science\n(zero-shot)", "Science\nspecialist",
             "Science\nto patents\n(zero-shot)", "Patent\nspecialist"]
    bars(ax, range(4), vals, 0.52, [C["sci"], C["spec"], C["zero"],
                                    C["spec"]], yerr=sds)
    ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=7)
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("Test AUC")
    style(ax)
    panel(ax, "b")

    ax = fig.add_subplot(gs[1, :])
    e1 = pd.read_csv(f"{RES}/e1r3_summary.csv")
    lodo = e1[e1["regime"] == "rand"]["LODO_vs_SPEC"]
    e3 = pd.read_csv(f"{RES}/e3_granularity.csv")
    cn_ratio = off.loc["CN", "GFM_noH04_AUC"] / off.loc["CN", "SPEC_AUC"]
    cx = ctrl.set_index("network")
    labels = ["Unseen tech.\ndomains", "Subclass\nresolution",
              "Science\n(OpenAlex)", "Foreign office\n(China)",
              "Q&A social\n(MathOverflow)", "Messaging\n(CollegeMsg)"]
    vals = [lodo.mean(),
            e3["GFM_maingroup_to_subclass_AUC"].iloc[0]
            / e3["subclass_specialist_AUC"].iloc[0],
            0.9421 / 0.9762, cn_ratio,
            cx.loc["mathoverflow", "transfer_ratio"],
            cx.loc["collegemsg", "transfer_ratio"]]
    errs = [lodo.std(), np.nan, np.nan, np.nan,
            cx.loc["mathoverflow", "ratio_sd"],
            cx.loc["collegemsg", "ratio_sd"]]
    grad = ["#2f7d5e", "#4f8d6a", "#7d9d6d", "#c98a3d", "#c26649",
            "#c0394b"]
    x = np.arange(len(vals))
    bars(ax, x, vals, 0.55, grad, yerr=errs)
    for i, v in enumerate(vals):
        if v > 0.93:
            ax.text(i, v - 0.055, f"{v:.2f}", ha="center", fontsize=7.5,
                    color="white", fontweight="bold", zorder=5)
        else:
            ax.text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=7.5,
                    color="#374151", fontweight="bold")
    ax.axhline(1.0, color="#4b5563", lw=1.0, ls="--", zorder=4)
    ax.text(5.45, 1.015, "specialist parity", fontsize=7,
            ha="right", color="#4b5563")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0.5, 1.12)
    ax.set_ylabel("Transfer ratio\n(zero-shot / specialist)")
    style(ax)
    panel(ax, "c", dx=-0.055)
    save(fig, "fig5_boundaries.png")


def fig6():
    tk = pd.read_csv(f"{RES}/prospective_topk.csv")
    auc = pd.read_csv(f"{RES}/prospective_auc.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.1),
                             gridspec_kw={"width_ratios": [1.2, 2],
                                          "wspace": 0.35})
    ax = axes[0]
    vals = [auc["test_AUC"].mean(), auc["test_AP"].mean()]
    sds = [auc["test_AUC"].std(), auc["test_AP"].std()]
    bars(ax, range(2), vals, 0.45, C["single"], yerr=sds)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=7.5,
                color="#374151")
    ax.set_xticks(range(2))
    ax.set_xticklabels(["AUC", "Average\nprecision"])
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("2021-23 realization")
    style(ax)
    panel(ax, "a", dx=-0.22)

    ax = axes[1]
    piv = tk.pivot_table(index="model", columns="K", values="precision")
    gfm = piv.loc[[m for m in piv.index
                   if str(m).startswith("GFM")]].mean()
    Ks = [100, 500, 1000, 5000]
    for vals_, col, mk, lab in [
            ([piv.loc["CN", k] for k in Ks], C["heur"], "o",
             "Common neighbours"),
            ([piv.loc["AA", k] for k in Ks], "#5b8db0", "s",
             "Adamic-Adar"),
            ([gfm[k] for k in Ks], C["single"], "^",
             "Pre-trained model")]:
        ax.plot(Ks, vals_, marker=mk, ms=4.5, lw=1.4, color=col,
                label=lab, markeredgecolor="white", markeredgewidth=0.5)
    ax.axhline(piv.loc["random_base", 100], color="#9ca3af", lw=0.9,
               ls="--", label="Chance")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Top-K predictions (of 54M candidates)")
    ax.set_ylabel("Precision (realized 2021-23)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(which="both", color="#e5e7eb", lw=0.5, ls=(0, (2, 2)))
    ax.legend(frameon=False, fontsize=6.6)
    panel(ax, "b", dx=-0.14)
    fig.tight_layout()
    save(fig, "fig6_prospective.png")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6()
