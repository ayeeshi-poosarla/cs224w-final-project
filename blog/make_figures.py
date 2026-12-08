"""Figures for the Medium post (aggregate numbers only; no participant's raw data is plotted).

    python blog/make_figures.py          (from the repository root; after evaluation/evaluate_all.py)

fig_graph_construction   one 7-day window as a graph: a node per (day, modality), the three edge types
fig_<model>_results      a model vs the CS230 baselines on every task and split (95% CIs over participants)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "blog" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
INK, GRID, MUTED = "#222222", "#e6e6e6", "#8a8a8a"
COL = {"calendar": "#8a8a8a", "person_calendar": "#c27c2c", "gcn": "#1f5fbf", "rgcn": "#2a9d8f", "gat": "#7b4fb5",
       "gps": "#c0392b"}
NAME = {"calendar": "Cycle-day calendar", "person_calendar": "Personalized calendar", "gcn": "GCN", "rgcn": "RGCN",
        "gat": "GAT", "gps": "GraphGPS"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": INK, "axes.linewidth": 0.6,
                     "xtick.color": INK, "ytick.color": INK})
MODALITIES = ["heart rate", "skin temp.", "HRV", "breathing", "sleep", "activity", "glucose", "symptoms"]


def graph_construction():
    """Nodes = (day, modality); edges: same day, same modality on adjacent days, other modality on adjacent days."""
    D, M = 7, 8
    missing = {(1, 6), (2, 6), (4, 2), (4, 3)}           # illustration of dropped (missing) modality-days
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    focus = (3, 0)                                        # show the edges of one node
    edges = {"same day": [], "same modality, adjacent day": [], "other modality, adjacent day": []}
    for m2 in range(M):
        if m2 != focus[1]:
            edges["same day"].append((focus, (focus[0], m2)))
    for d2 in (focus[0] - 1, focus[0] + 1):
        edges["same modality, adjacent day"].append((focus, (d2, focus[1])))
        for m2 in range(M):
            if m2 != focus[1]:
                edges["other modality, adjacent day"].append((focus, (d2, m2)))
    style = {"same day": ("#1f5fbf", "-"), "same modality, adjacent day": ("#c0392b", "-"),
             "other modality, adjacent day": ("#2a9d8f", (0, (3, 2)))}
    for name, es in edges.items():
        c, ls = style[name]
        for (d1, m1), (d2, m2) in es:
            if (d2, m2) in missing:
                continue
            ax.plot([d1, d2], [m1, m2], color=c, lw=1.1, ls=ls, alpha=0.8, zorder=1)
        ax.plot([], [], color=c, ls=ls, lw=1.5, label=name)
    for d in range(D):
        for m in range(M):
            if (d, m) in missing:
                ax.scatter(d, m, s=70, facecolor="white", edgecolor="#bbbbbb", lw=0.8, ls=(0, (2, 2)), zorder=2)
            else:
                ax.scatter(d, m, s=70, color="#1f5fbf" if (d, m) == focus else "#555555", zorder=3,
                           edgecolor="white", lw=1.2)
    ax.axvspan(D - 1.45, D - 0.55, color="#f2a600", alpha=0.15, lw=0)
    ax.text(D - 1, -0.75, "target day: predict LH, E3G", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(D)); ax.set_xticklabels([f"t−{D - 1 - d}" if d < D - 1 else "t" for d in range(D)])
    ax.set_yticks(range(M)); ax.set_yticklabels(MODALITIES)
    ax.set_ylim(M - 0.4, -1.1)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.scatter([], [], s=50, facecolor="white", edgecolor="#bbbbbb", ls=(0, (2, 2)), label="missing (node dropped)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.08), ncol=4, frameon=False, fontsize=7.5, handlelength=2)
    ax.set_title("One example = a 7-day window as a graph (edges shown for one node)", fontsize=9.5, loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_graph_construction.{ext}", dpi=250, bbox_inches="tight")
    plt.close(fig)


def model_results(model):
    """One panel per task: the model vs the calendar baselines on each split (point = estimate, line = 95% CI)."""
    tabs = {s: pd.read_csv(RES / f"comparison_{s}.csv") for s in ("loso", "days", "preprocessing")}
    split_name = {"loso": "LOSO", "days": "First\n30 days", "preprocessing": "60/20/20\nby date"}
    panels = [("lh", "pearson", "LH level: Pearson r"), ("e3g", "pearson", "E3G level: Pearson r"),
              ("lh_surge", "balanced_accuracy", "LH surge: balanced accuracy"),
              ("e3g_level", "balanced_accuracy", "E3G low/mid/high: balanced acc.")]
    lo_hi = {"pearson": ("pearson_lo", "pearson_hi"), "balanced_accuracy": ("bal_lo", "bal_hi")}
    who = ["calendar", "person_calendar", model]
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.0), sharex=True)
    for ax, (task, metric, title) in zip(axes, panels):
        for j, m in enumerate(who):
            for i, s in enumerate(tabs):
                r = tabs[s][(tabs[s].task == task) & (tabs[s].model == m)]
                if r.empty or not np.isfinite(r[metric].iloc[0]):
                    continue
                x = i + (j - 1) * 0.22
                lo, hi = r[lo_hi[metric][0]].iloc[0], r[lo_hi[metric][1]].iloc[0]
                ax.plot([x, x], [lo, hi], color=COL[m], lw=1.6, solid_capstyle="round")
                ax.scatter(x, r[metric].iloc[0], color=COL[m], s=28, zorder=3, edgecolor="white", lw=0.8,
                           label=NAME[m] if (i == 0 or (m == "person_calendar" and i == 1)) else None)
        chance = {"pearson": 0, "balanced_accuracy": 0.5 if task == "lh_surge" else 1 / 3}[metric]
        ax.axhline(chance, color=MUTED, lw=0.8, ls=":")
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_xticks(range(3)); ax.set_xticklabels(split_name.values(), fontsize=7)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, l = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_{model}_results.{ext}", dpi=250, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    graph_construction()
    for m in ("gcn", "rgcn", "gat", "gps"):
        model_results(m)
    print("figures in", OUT)
