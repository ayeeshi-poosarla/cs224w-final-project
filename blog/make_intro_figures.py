"""Figures for section 1 of the Medium post (motivation, data, tasks, baselines). Aggregates only: no single
participant's data is shown.

    python blog/make_intro_figures.py        (from the repository root; after evaluation/evaluate_all.py)

fig_hormones_by_cycle_day   LH and E3G by day since period start: median and interquartile range over all
                            hormone-test days (why a cycle-day calendar is the baseline, and why it is not enough)
fig_baselines_v2            the baselines, including Ridge / logistic regression, on every task and split (95% CIs over participants)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, OUT = ROOT / "data", ROOT / "results", ROOT / "blog" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
INK, GRID, MUTED = "#222222", "#e6e6e6", "#8a8a8a"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": INK, "axes.linewidth": 0.6,
                     "xtick.color": INK, "ytick.color": INK})


def hormones_by_cycle_day():
    d = pd.read_csv(DATA / "daily_table_cs230.csv")
    d = d[(d.study_interval == 2022) & d.days_since_period.notna()]
    d["cday"] = d.days_since_period.astype(int)
    d = d[d.cday <= 35]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9))
    for ax, (col, label, colour, ref) in zip(axes, [("lh", "LH (mIU/mL)", "#1f5fbf", 15),
                                                   ("estrogen", "E3G (ng/mL)", "#c27c2c", None)]):
        g = d.groupby("cday")[col]
        q = g.quantile([0.25, 0.5, 0.75]).unstack()
        n = g.count()
        q = q[n >= 20]                                     # cycle days with at least 20 measurements
        ax.fill_between(q.index, q[0.25], q[0.75], color=colour, alpha=0.18, lw=0, label="middle 50% of days")
        ax.plot(q.index, q[0.5], color=colour, lw=1.8, label="median")
        if ref:
            ax.axhline(ref, color="#c0392b", lw=0.9, ls="--")
            ax.text(q.index.max(), ref * 1.06, "surge: 15 mIU/mL", ha="right", va="bottom", fontsize=7.5, color="#c0392b")
            ax.set_yscale("log"); ax.set_yticks([1, 3, 10, 30]); ax.set_yticklabels(["1", "3", "10", "30"]); ax.minorticks_off()
        ax.set_xlabel("Days since period start")
        ax.set_title(label, fontsize=9.5, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_hormones_by_cycle_day.{ext}", dpi=250, bbox_inches="tight")
    plt.close(fig)


def baselines():
    tabs = {s: pd.read_csv(RES / f"comparison_{s}.csv") for s in ("loso", "days", "preprocessing")}
    split_name = {"loso": "LOSO", "days": "First\n30 days", "preprocessing": "60/20/20\nby date"}
    col = {"overall_median": "#bbbbbb", "calendar": "#555555", "person_median": "#e3a857", "person_calendar": "#c27c2c",
           "linear": "#2a9d8f"}
    name = {"overall_median": "Population median / majority class", "calendar": "Cycle-day calendar",
            "person_median": "Person's median / usual class", "person_calendar": "Personalized calendar",
            "linear": "Ridge / logistic regression"}
    panels = [("lh", "pearson", "LH level: Pearson r"), ("e3g", "pearson", "E3G level: Pearson r"),
              ("lh_surge", "balanced_accuracy", "LH surge: balanced accuracy"),
              ("e3g_level", "balanced_accuracy", "E3G low/mid/high: balanced acc.")]
    lo_hi = {"pearson": ("pearson_lo", "pearson_hi"), "balanced_accuracy": ("bal_lo", "bal_hi")}
    who = list(col)
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.0))
    for ax, (task, metric, title) in zip(axes, panels):
        for j, m in enumerate(who):
            for i, s in enumerate(tabs):
                r = tabs[s][(tabs[s].task == task) & (tabs[s].model == m)]
                if r.empty or not np.isfinite(r[metric].iloc[0]):
                    continue
                x = i + (j - 2) * 0.15
                ax.plot([x, x], [r[lo_hi[metric][0]].iloc[0], r[lo_hi[metric][1]].iloc[0]], color=col[m], lw=1.6)
                ax.scatter(x, r[metric].iloc[0], color=col[m], s=26, zorder=3, edgecolor="white", lw=0.8, label=name[m])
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
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04), fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_baselines_v2.{ext}", dpi=250, bbox_inches="tight")
    plt.close(fig)



def baseline_table_image():
    """Table 1 of section 1 as an image, because Medium has no tables (writes fig_table_baselines_v1.png)."""
    t = {s: pd.read_csv(RES / f"comparison_{s}.csv").set_index(["model", "task"]) for s in ("loso", "days")}
    cols = [("lh", "pearson", "pearson_lo", "pearson_hi"), ("e3g", "pearson", "pearson_lo", "pearson_hi"),
            ("lh_surge", "balanced_accuracy", "bal_lo", "bal_hi"), ("e3g_level", "balanced_accuracy", "bal_lo", "bal_hi")]
    rows = [("Leave one participant out", None, None), ("Cycle-day calendar", "loso", "calendar"),
            ("Ridge / logistic regression", "loso", "linear"), ("Temporal (first 30 days)", None, None),
            ("Cycle-day calendar", "days", "calendar"), ("Personalized calendar", "days", "person_calendar"),
            ("Ridge / logistic regression", "days", "linear")]
    header = ["Baseline", "LH level\n(Pearson r)", "E3G level\n(Pearson r)", "LH surge\n(balanced acc.)", "E3G classes\n(balanced acc.)"]
    fig, ax = plt.subplots(figsize=(8.6, 2.9)); ax.axis("off")
    xs = [0.0, 0.36, 0.52, 0.68, 0.84]
    for x, h in zip(xs, header):
        ax.text(x, 0.97, h, ha="left", va="top", fontsize=8.5, fontweight="bold", color=INK, transform=ax.transAxes)
    ax.plot([0, 1], [0.83, 0.83], color=INK, lw=0.8, transform=ax.transAxes)
    y = 0.77
    for label, split, model in rows:
        if split is None:
            ax.text(0, y, label, ha="left", va="top", fontsize=8.5, style="italic", color=MUTED, transform=ax.transAxes)
        else:
            ax.text(0.015, y, label, ha="left", va="top", fontsize=8.5, color=INK, transform=ax.transAxes)
            for x, (task, m, lo, hi) in zip(xs[1:], cols):
                r = t[split].loc[(model, task)]
                ax.text(x, y, f"{r[m]:.2f} [{r[lo]:.2f}, {r[hi]:.2f}]", ha="left", va="top", fontsize=8.5, color=INK,
                        transform=ax.transAxes)
        y -= 0.105
    ax.plot([0, 1], [y + 0.04, y + 0.04], color=INK, lw=0.8, transform=ax.transAxes)
    fig.savefig(OUT / "fig_table_baselines_v1.png", dpi=250, bbox_inches="tight")
    plt.close(fig)




def all_baselines_v3():
    """fig_baselines_v3 (figure) and fig_table_baselines_v2 (table image): every baseline, including the CS230 deep
    models, from results/comparison_v2_<split>.csv. New files; earlier versions are kept."""
    tabs = {s: pd.read_csv(RES / f"comparison_v2_{s}.csv") for s in ("loso", "days", "preprocessing")}
    col = {"calendar": "#555555", "person_calendar": "#c27c2c", "linear": "#2a9d8f", "cnn": "#8fb4e8",
           "cnn_md": "#1f5fbf", "gru": "#c9a3e6", "gru_md": "#7b4fb5"}
    name = {"calendar": "Cycle-day calendar", "person_calendar": "Personalized calendar",
            "linear": "Ridge / logistic regression", "cnn": "1D CNN", "cnn_md": "1D CNN + MD", "gru": "GRU",
            "gru_md": "GRU + MD"}
    split_name = {"loso": "LOSO", "days": "First\n30 days", "preprocessing": "60/20/20\nby date"}
    panels = [("lh", "pearson", "LH level: Pearson r"), ("e3g", "pearson", "E3G level: Pearson r"),
              ("lh_surge", "balanced_accuracy", "LH surge: balanced accuracy"),
              ("e3g_level", "balanced_accuracy", "E3G low/mid/high: balanced acc.")]
    lo_hi = {"pearson": ("pearson_lo", "pearson_hi"), "balanced_accuracy": ("bal_lo", "bal_hi")}
    who = list(col)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2))
    for ax, (task, metric, title) in zip(axes, panels):
        for j, m in enumerate(who):
            for i, s in enumerate(tabs):
                r = tabs[s][(tabs[s].task == task) & (tabs[s].model == m)]
                if r.empty or not np.isfinite(r[metric].iloc[0]):
                    continue
                x = i + (j - 3) * 0.11
                ax.plot([x, x], [r[lo_hi[metric][0]].iloc[0], r[lo_hi[metric][1]].iloc[0]], color=col[m], lw=1.3)
                ax.scatter(x, r[metric].iloc[0], color=col[m], s=18, zorder=3, edgecolor="white", lw=0.6, label=name[m])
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
    fig.legend(h, l, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.03), fontsize=7.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    assert not (OUT / "fig_baselines_v3.png").exists()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_baselines_v3.{ext}", dpi=250, bbox_inches="tight")
    plt.close(fig)

    t = {s: tabs[s].set_index(["model", "task"]) for s in ("loso", "days")}
    cols = [("lh", "pearson", "pearson_lo", "pearson_hi"), ("e3g", "pearson", "pearson_lo", "pearson_hi"),
            ("lh_surge", "balanced_accuracy", "bal_lo", "bal_hi"), ("e3g_level", "balanced_accuracy", "bal_lo", "bal_hi")]
    rows = [("Leave one participant out", None, None)] + [(name[m], "loso", m) for m in who if m != "person_calendar"] + \
           [("Temporal (first 30 days)", None, None)] + [(name[m], "days", m) for m in who]
    header = ["Baseline", "LH level\n(Pearson r)", "E3G level\n(Pearson r)", "LH surge\n(balanced acc.)", "E3G classes\n(balanced acc.)"]
    fig, ax = plt.subplots(figsize=(9.4, 5.2)); ax.axis("off")
    xs = [0.0, 0.31, 0.485, 0.66, 0.835]
    for x, hd in zip(xs, header):
        ax.text(x, 0.99, hd, ha="left", va="top", fontsize=8.5, fontweight="bold", color=INK, transform=ax.transAxes)
    ax.plot([0, 1], [0.915, 0.915], color=INK, lw=0.8, transform=ax.transAxes)
    y, step = 0.885, 0.058
    for label, split, model in rows:
        if split is None:
            ax.text(0, y, label, ha="left", va="top", fontsize=8.5, style="italic", color=MUTED, transform=ax.transAxes)
        else:
            ax.text(0.015, y, label, ha="left", va="top", fontsize=8.5, color=INK, transform=ax.transAxes)
            for x, (task, m, lo, hi) in zip(xs[1:], cols):
                r = t[split].loc[(model, task)]
                ax.text(x, y, f"{r[m]:.2f} [{r[lo]:.2f}, {r[hi]:.2f}]", ha="left", va="top", fontsize=8.5, color=INK,
                        transform=ax.transAxes)
        y -= step
    ax.plot([0, 1], [y + 0.02, y + 0.02], color=INK, lw=0.8, transform=ax.transAxes)
    assert not (OUT / "fig_table_baselines_v2.png").exists()
    fig.savefig(OUT / "fig_table_baselines_v2.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    # each figure is written to its own versioned file; pass the ones to (re)build
    import sys
    jobs = {"--cycle": hormones_by_cycle_day, "--baselines": baselines, "--table": baseline_table_image,
            "--all-v3": all_baselines_v3}
    for flag, fn in jobs.items():
        if flag in sys.argv:
            fn()
    print("figures in", OUT)
