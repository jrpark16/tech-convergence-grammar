# -*- coding: utf-8 -*-
"""Reproduce the design-rationale schematic figure."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mp  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "text.color": "#1f2937"})

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "output", "figures", "paper")

BLUE, RED, GREY, GREEN = "#1f6fb4", "#d1495b", "#8a8a8a", "#2e8b6e"


def band(ax, fc):
    ax.add_patch(mp.FancyBboxPatch(
        (0.002, 0.01), 0.996, 0.97, boxstyle="round,pad=0.004",
        fc=fc, ec="#c9d4de", lw=0.8, transform=ax.transAxes,
        zorder=-5, clip_on=False))


def mini_net(ax, cx, cy, r, seed, node_col, n=9, strip=False):
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * np.pi, n)
    rr = rng.uniform(0.35, 1.0, n) * r
    xs, ys = cx + rr * np.cos(th), cy + 0.75 * rr * np.sin(th)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.22:
                ax.plot([xs[i], xs[j]], [ys[i], ys[j]], lw=0.5,
                        color="#9fb2c2", zorder=1)
    cols = (node_col if isinstance(node_col, list)
            else [node_col] * n)
    ax.scatter(xs, ys, s=26 if not strip else 20, c=cols, zorder=2,
               edgecolors="white", linewidths=0.4)
    return xs, ys


def model_box(ax, x, y, w, h, text, fc="#eef3f8"):
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h,
                                   boxstyle="round,pad=0.05", fc=fc,
                                   ec="#41586e", lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=8.4)


def arrow(ax, x0, y0, x1, y1, col="#41586e", lw=1.2, style="->"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, lw=lw, color=col))


def panel_a(ax):
    ax.set_xlim(0, 32); ax.set_ylim(0, 10); ax.axis("off")
    ax.text(5.0, 9.45, "Status quo: one model per domain",
            fontsize=9.2, fontweight="bold", ha="center", va="top")
    doms = [("#e07a5f", 1.8), ("#81b29a", 4.6), ("#457b9d", 7.4)]
    for col, cx in doms:
        mini_net(ax, cx, 6.9, 1.15, int(cx * 10), col, n=8)
        arrow(ax, cx, 5.5, cx, 4.6)
        model_box(ax, cx - 1.15, 3.0, 2.3, 1.5, "model")
    ax.text(4.6, 1.6, "labels, features, thresholds\nre-tuned per field",
            fontsize=7.8, ha="center", style="italic", color="#555555")
    ax.plot([9.9, 9.9], [0.8, 9.6], color="#b7c4cf", lw=0.8, ls=":")
    ax.text(15.0, 9.45, "This work: one identity-free model",
            fontsize=9.2, fontweight="bold", ha="center", va="top")
    for col, cx in [("#e07a5f", 12.4), ("#81b29a", 15.0),
                    ("#457b9d", 17.6)]:
        mini_net(ax, cx, 7.45, 0.95, int(cx * 7), GREY, n=8, strip=True)
    ax.text(15.0, 5.65, "class identities removed:\nstructural roles only",
            fontsize=7.8, ha="center", style="italic", color="#555555")
    for cx in (12.4, 15.0, 17.6):
        arrow(ax, cx, 5.0, 15.0, 4.4, lw=1.0)
    model_box(ax, 12.2, 2.6, 5.6, 1.7, "one\npre-trained model",
              fc="#dcebf7")
    ax.plot([20.1, 20.1], [0.8, 9.6], color="#b7c4cf", lw=0.8, ls=":")
    ax.text(25.6, 9.45, "Zero-shot deployment", fontsize=9.2,
            fontweight="bold", ha="center", va="top")
    model_box(ax, 21.0, 6.55, 4.0, 1.7, "pre-trained\nmodel",
              fc="#dcebf7")
    targets = [("unseen domain", 27.2, 8.6, GREEN),
               ("1980s network", 27.2, 6.9, GREEN),
               ("IPC / subclass", 27.2, 5.2, GREEN),
               ("science", 27.2, 3.5, GREEN),
               ("social network", 27.2, 1.8, RED)]
    for name, tx, ty, col in targets:
        arrow(ax, 25.2, 7.4, tx - 0.4, ty, col=col, lw=1.2)
        ax.text(tx, ty, name, fontsize=8.2, va="center", color=col,
                ha="left")
    ax.text(28.4, 0.9, "breaks", fontsize=7.4, color=RED, ha="left",
            style="italic")


def panel_b(ax):
    ax.set_xlim(0, 30); ax.set_ylim(0, 10); ax.axis("off")
    y = 6.6
    ax.add_patch(mp.Rectangle((1.5, y - 0.55), 16.2, 1.1, fc="#dcebf7",
                              ec="none"))
    ax.add_patch(mp.Rectangle((17.7, y - 0.55), 3.2, 1.1, fc="#fff0d9",
                              ec="none"))
    ax.add_patch(mp.Rectangle((20.9, y - 0.55), 3.2, 1.1, fc="#fbe3e4",
                              ec="none"))
    arrow(ax, 1.0, y, 25.4, y, lw=1.3)
    for x, lab in [(1.5, "1976"), (17.7, "cutoff\n2012"),
                   (20.9, "2015"), (24.1, "2018")]:
        ax.plot([x, x], [y - 0.55, y + 0.55], color="#41586e", lw=0.9)
        ax.text(x, y + 1.2, lab, fontsize=8.2, ha="center")
    ax.text(9.6, y - 1.35, "training network  (edges observed)",
            fontsize=8.5, ha="center", color="#1f4e79")
    ax.text(19.3, y - 1.6, "validation\nnew pairs", fontsize=7.8,
            ha="center", color="#8a6d3b")
    ax.text(23.2, y - 2.6, "test: first-time pairs,\nsupport >= 3 patents",
            fontsize=7.8, ha="center", color="#a94442")
    ax.scatter([26.9, 29.1], [7.6, 7.6], s=60, c=[BLUE, GREEN],
               edgecolors="white", zorder=3)
    ax.plot([26.9, 29.1], [7.6, 7.6], ls=":", color="#999999", lw=1.2)
    ax.text(28.0, 8.5, "absent before cutoff", fontsize=7.6,
            ha="center", color="#777777")
    ax.scatter([26.9, 29.1], [5.3, 5.3], s=60, c=[BLUE, GREEN],
               edgecolors="white", zorder=3)
    ax.plot([26.9, 29.1], [5.3, 5.3], color=RED, lw=2.0)
    ax.text(28.0, 3.9, "first co-classified\nin test window",
            fontsize=7.6, ha="center", color=RED)
    ax.text(15.0, 2.1,
            "era experiments repeat the design at cutoffs 1980-2012; "
            "prospective test at cutoff 2018, realization 2021-23",
            fontsize=8.0, ha="center", style="italic", color="#555555")


def panel_c(ax):
    ax.set_xlim(0, 30); ax.set_ylim(0, 10); ax.axis("off")

    def pairviz(cx, du, dv, linked, label, sub, col):
        rng = np.random.default_rng(int(cx * 3))
        for node_x, d in [(cx - 1.5, du), (cx + 1.5, dv)]:
            th = rng.uniform(0, 2 * np.pi, d)
            ax.plot(np.vstack([np.full(d, node_x),
                               node_x + 1.15 * np.cos(th)]),
                    np.vstack([np.full(d, 6.4),
                               6.4 + 0.9 * np.sin(th)]),
                    lw=0.5, color="#b7c4cf", zorder=1)
        ax.scatter([cx - 1.5, cx + 1.5], [6.4, 6.4], s=95,
                   c=[BLUE, GREEN], edgecolors="white", zorder=3)
        ax.plot([cx - 1.5, cx + 1.5], [6.4, 6.4],
                color=col if linked else "#999999",
                ls="-" if linked else ":", lw=2.0 if linked else 1.2,
                zorder=2)
        ax.text(cx, 3.5, label, fontsize=8.6, ha="center",
                fontweight="bold")
        ax.text(cx, 2.2, sub, fontsize=7.6, ha="center",
                color="#555555", style="italic")

    pairviz(4.5, 9, 8, True, "positive pair",
            "hubs that will combine", RED)
    pairviz(13.0, 2, 1, False, "random negative",
            "low degree gives it away:\nheuristics look strong", GREY)
    pairviz(20.3, 9, 8, False, "degree-matched negative",
            "same degree profile:\nonly structure can tell", GREY)
    arrow(ax, 15.9, 6.4, 17.3, 6.4, col="#41586e", lw=1.1)
    ax.text(24.2, 6.4, "CN/AA: 0.91 -> 0.63\nGFM: parity kept",
            fontsize=8.0, va="center", ha="left", color="#333333")


def main():
    fig = plt.figure(figsize=(7.5, 8.2))
    ax_a = fig.add_axes([0.02, 0.675, 0.96, 0.30])
    band(ax_a, "#f4f8fb"); panel_a(ax_a)
    ax_b = fig.add_axes([0.02, 0.345, 0.96, 0.29])
    band(ax_b, "#f6f9f4"); panel_b(ax_b)
    ax_c = fig.add_axes([0.02, 0.015, 0.96, 0.29])
    band(ax_c, "#faf5f2"); panel_c(ax_c)
    fig.text(0.02, 0.975, "a", fontsize=13, fontweight="bold")
    fig.text(0.02, 0.645, "b", fontsize=13, fontweight="bold")
    fig.text(0.02, 0.315, "c", fontsize=13, fontweight="bold")
    fig.savefig(os.path.join(FIG, "fig7_mechanism.png"), dpi=300,
                bbox_inches="tight")
    print("saved fig7_mechanism.png")


if __name__ == "__main__":
    main()
