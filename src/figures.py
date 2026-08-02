"""Regenerate both paper figures from the result files.

Figures read from results/ rather than from literals, so a figure cannot
disagree with the table beside it. That failure is easy to introduce when a
superseded run leaves a stale PNG on disk.
"""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from . import config as C

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.edgecolor": "#333333",
})

INK, ACC, GREY = "#1f3b73", "#b3402f", "#8a8a8a"
N_FOLDS_TOTAL = len(C.SEEDS) * C.N_FOLDS


def fig_ranking() -> None:
    agg = pd.read_csv(C.RESULTS / "shap_rank_stability_w10.csv", index_col=0)
    top = agg.head(C.K_STAR)

    names = [n.replace("network_", "") for n in top.index]
    shap_v = top["mean_abs_shap"].to_numpy()
    rmean = top["mean_rank"].to_numpy()
    rsd = top["sd_rank"].fillna(0).to_numpy()
    freq = top["top15_freq"].to_numpy()

    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(3.45, 3.05), sharey=True,
        gridspec_kw={"width_ratios": [2.15, 1.0], "wspace": 0.10})

    ypos = np.arange(len(top))[::-1]
    colours = [INK if f == N_FOLDS_TOTAL else ACC for f in freq]

    axL.barh(ypos, shap_v, height=0.68, color=colours, edgecolor="none")
    for y, v in zip(ypos, shap_v):
        axL.text(v + 0.012, y, f"{v:.3f}", va="center", ha="left",
                 fontsize=5.4, color="#444444")
    axL.set_yticks(ypos)
    axL.set_yticklabels(names, fontsize=6.0)
    axL.set_xlim(0, shap_v.max() * 1.2)
    axL.set_xlabel("mean |SHAP|, class- and fold-averaged", fontsize=6.4)
    axL.xaxis.grid(True, lw=0.35, color="#dddddd")
    axL.set_axisbelow(True)
    for s in ("top", "right"):
        axL.spines[s].set_visible(False)

    axR.errorbar(rmean, ypos, xerr=rsd, fmt="o", ms=2.6, lw=0.8, capsize=1.6,
                 color=INK, ecolor=GREY, mfc="white", mew=0.8, zorder=3)
    for y, r, f in zip(ypos, rmean, freq):
        if f < N_FOLDS_TOTAL:
            axR.plot(r, y, "o", ms=2.6, color=ACC, zorder=4)
    axR.axvline(C.K_STAR + 0.5, ls=":", lw=0.7, color=ACC)
    axR.set_xlim(0, 21)
    axR.set_xticks([1, 5, 10, 15, 20])
    axR.set_xlabel(f"rank across {N_FOLDS_TOTAL} folds", fontsize=6.4)
    axR.xaxis.grid(True, lw=0.35, color="#dddddd")
    axR.set_axisbelow(True)
    for s in ("top", "right"):
        axR.spines[s].set_visible(False)
    axR.tick_params(axis="y", length=0)

    axL.legend(handles=[
        Line2D([0], [0], color=INK, lw=4,
               label=f"top-{C.K_STAR} in all {N_FOLDS_TOTAL} folds"),
        Line2D([0], [0], color=ACC, lw=4,
               label=f"top-{C.K_STAR} in some folds"),
    ], loc="lower right", fontsize=5.4, frameon=False,
        handlelength=1.2, borderaxespad=0.2)

    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES / f"fig1_shap_ranking.{ext}",
                    dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig_sweep() -> None:
    s = pd.read_csv(C.RESULTS / "ksweep_summary_w10.csv")
    k, m, sd = s["k"].to_numpy(), s["mean"].to_numpy(), s["std"].to_numpy()
    full = m[k == 64][0]
    at_star = m[k == C.K_STAR][0]

    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    ax.axhspan(full - C.EQUIVALENCE_MARGIN, full + C.EQUIVALENCE_MARGIN,
               color=INK, alpha=0.07, lw=0)
    ax.axhline(full, ls="--", lw=0.7, color=GREY)
    ax.errorbar(k, m, yerr=sd, fmt="-o", ms=3.4, lw=1.1, capsize=2.2,
                color=INK, ecolor=INK, mfc="white", mew=1.0, zorder=3)
    ax.axvline(C.K_STAR, ls=":", lw=0.8, color=ACC)

    ax.annotate(f"k* = {C.K_STAR}\n{at_star / full:.1%} retained",
                xy=(C.K_STAR, at_star), xytext=(19.5, 0.9425),
                fontsize=6.0, color=ACC,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=ACC))
    ax.text(64, full + 0.0045,
            f"full model \u00b1 {C.EQUIVALENCE_MARGIN}\nequivalence margin",
            fontsize=5.6, color="#555555", ha="right", va="bottom")

    ax.set_xlabel("number of SHAP-ranked network features (k)", fontsize=6.8)
    ax.set_ylabel("macro-F1", fontsize=6.8)
    ax.set_ylim(float((m - sd).min()) - 0.008, 0.996)
    ax.set_xlim(0, 69)
    ax.set_xticks([5, 10, 15, 20, 30, 40, 50, 64])
    ax.yaxis.grid(True, lw=0.35, color="#dddddd")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    for ext in ("png", "pdf"):
        fig.savefig(C.FIGURES / f"fig2_ksweep.{ext}",
                    dpi=600, bbox_inches="tight")
    plt.close(fig)


def run() -> None:
    fig_ranking()
    fig_sweep()
    print(f"figures written to {C.FIGURES}")


if __name__ == "__main__":
    run()
