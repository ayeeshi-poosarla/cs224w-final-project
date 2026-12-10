"""Score every model and baseline the same way, on the same test windows.

    python evaluation/evaluate_all.py            (from the repository root; after baselines/cs230_baselines.py)

Reads results/<model>_<setting>/predictions*.csv (GCN, RGCN, GAT, GPS from the Colab notebooks; baselines from
baselines/cs230_baselines.py). Metrics:
  regression       MAE in original units (mIU/mL, ng/mL) and Pearson r on log(1 + level), each computed per
                   participant (Pearson needs >= 5 test days) and averaged, as in the notebooks
  classification   accuracy (as in the notebooks) and balanced accuracy (mean recall over classes; robust to the
                   rare LH surge class), pooled over test windows; AUROC for LH surge (models and calendars only)
95% CIs: 2,000 bootstrap resamples of participants. Writes results/comparison<TAG>_<split>.csv and results/comparison<TAG>.md, TAG from --tag (existing files are
never overwritten; the committed results use --tag _v2)
(aggregate numbers only, safe to commit).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODELS = ["gcn", "rgcn", "gat", "gps"]
BASELINES = ["overall_median", "calendar", "person_median", "person_calendar", "linear", "cnn", "cnn_md", "gru", "gru_md"]
TASKS = ["lh", "e3g", "lh_surge", "e3g_level"]
SPLITS = {"loso": ("loso", "predictions.csv"), "days": ("temporal", "predictions_days.csv"),
          "preprocessing": ("temporal", "predictions_preprocessing.csv")}
MIN_DAYS_CORR, N_BOOT = 5, 2000
rng = np.random.default_rng(0)


def load(split):
    """stack every model's and baseline's test predictions for one split into one table."""
    setting, fname = SPLITS[split]
    frames = [pd.read_csv(RES / f"{m}_{setting}" / fname, dtype={"id": str}) for m in MODELS]
    frames.append(pd.read_csv(RES / f"baselines_{setting}" / fname, dtype={"id": str}))
    deep = RES / f"cs230_deep_{setting}" / fname          # CS230 CNN / GRU (baselines/cs230_deep_baselines.py)
    if deep.exists():
        frames.append(pd.read_csv(deep, dtype={"id": str}))
    return pd.concat(frames, ignore_index=True)


def per_participant_reg(g):
    """MAE (original units) and Pearson r on log(1 + level) for each participant."""
    out = []
    for pid, h in g.groupby("id"):
        yt, yp = h.y_true.to_numpy(float), h.y_pred.to_numpy(float)
        lt, lp = np.log1p(yt), np.log1p(yp)
        ok = len(yt) >= MIN_DAYS_CORR and np.ptp(lt) > 0 and np.ptp(lp) > 0
        out.append((pid, np.mean(np.abs(yp - yt)), np.corrcoef(lt, lp)[0, 1] if ok else np.nan))
    return pd.DataFrame(out, columns=["id", "mae", "pearson"])


def boot_mean(v):
    """mean of the per-participant values, with a 95% bootstrap CI over participants."""
    v = v[np.isfinite(v)]
    b = rng.choice(v, (N_BOOT, len(v))).mean(1)
    return v.mean(), *np.percentile(b, [2.5, 97.5])


def boot_pooled(g, fn):
    """Pooled metric with a participant bootstrap."""
    groups = {pid: h for pid, h in g.groupby("id")}
    keys = np.array(list(groups))
    est = fn(g)
    vals = []
    for _ in range(N_BOOT):
        s = pd.concat([groups[k] for k in rng.choice(keys, len(keys))])
        try:
            vals.append(fn(s))
        # skip resamples where the metric is undefined, for example AUROC when only one class is drawn
        except ValueError:
            continue
    return est, *np.percentile(vals, [2.5, 97.5])


def score(split):
    """every metric for every model and task on one split, one row per model and task."""
    preds = load(split)
    rows = []
    for task in TASKS:
        for model, g in preds[preds.task == task].groupby("model", sort=False):
            r = {"split": split, "task": task, "model": model, "n_participants": g.id.nunique(), "n_windows": len(g)}
            if task in ("lh", "e3g"):
                per = per_participant_reg(g)
                for m in ("mae", "pearson"):
                    r[m], r[f"{m}_lo"], r[f"{m}_hi"] = boot_mean(per[m].to_numpy(float))
            else:
                r["accuracy"] = float((g.y_true == g.y_pred).mean())
                r["balanced_accuracy"], r["bal_lo"], r["bal_hi"] = boot_pooled(
                    g, lambda s: balanced_accuracy_score(s.y_true, s.y_pred))
                if task == "lh_surge" and model not in ("overall_median", "person_median"):  # constant predictors have no AUROC
                    r["auroc"], r["auroc_lo"], r["auroc_hi"] = boot_pooled(g, lambda s: roc_auc_score(s.y_true, s.p_surge))
            rows.append(r)
    return pd.DataFrame(rows)


def fmt(v, lo, hi, d=2):
    """format a value with its CI, or a dash if it is missing."""
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]" if np.isfinite(v) else "–"


if __name__ == "__main__":
    import sys
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    assert not (RES / f"comparison{tag}.md").exists(), f"comparison{tag}.md exists; use a new --tag"
    md = ["# Model comparison (generated by evaluation/evaluate_all.py)", ""]
    order = {m: i for i, m in enumerate(BASELINES + MODELS)}
    for split in SPLITS:
        t = score(split)
        t.to_csv(RES / f"comparison{tag}_{split}.csv", index=False)
        # tasks in TASKS order, then baselines before the graph models
        t = t.sort_values(["task", "model"], key=lambda s: s.map(order) if s.name == "model" else s.map(TASKS.index))
        md += [f"## {split}", "", "| Task | Model | MAE | Pearson r | Accuracy | Balanced accuracy | AUROC |", "|---|---|---|---|---|---|---|"]
        for _, r in t.iterrows():
            g = lambda k: r.get(k, np.nan)
            # accuracy is printed without fmt, so a missing value shows as nan and is swapped for a dash
            md.append(f"| {r.task} | {r.model} | {fmt(g('mae'), g('mae_lo'), g('mae_hi'), 1 if r.task == 'e3g' else 2)} | "
                      f"{fmt(g('pearson'), g('pearson_lo'), g('pearson_hi'))} | "
                      f"{g('accuracy'):.2f} | " .replace("nan", "–") +
                      f"{fmt(g('balanced_accuracy'), g('bal_lo'), g('bal_hi'))} | {fmt(g('auroc'), g('auroc_lo'), g('auroc_hi'))} |")
        md.append("")
    (RES / f"comparison{tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
