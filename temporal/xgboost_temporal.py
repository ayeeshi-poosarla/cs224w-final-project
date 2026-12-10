#!/usr/bin/env python3
"""XGBoost baselines with a personalized temporal split on mcPHASES.

Reads the shared preprocessing outputs (processing/preprocess_cs224w.py, default --days 7), as linear_temporal.py does:
    processing/output/cs224w_2022_only/graph_inputs.npz
    processing/output/cs224w_2022_only/examples_index.csv
    processing/output/daily_table_2022_only.csv   (only to find each interval's first day)
Each example is the 7-day window ending on a hormone day (8 modality nodes per day), flattened to one tabular row.
Missing features are passed to XGBoost as NaN (it learns a default split direction), so nothing is imputed.

Tasks, all about the window's last day:
    lh         regression of log(1 + LH); MAE in mIU/mL, Pearson r on the log scale
    e3g        regression of log(1 + E3G); MAE in ng/mL, Pearson r on the log scale
    lh_surge   binary (accuracy): LH >= 15 mIU/mL (Leiva et al. 2026, ultrasound-confirmed ovulation; --lh-surge to change)
    e3g_level  3 classes (accuracy), E3G low / medium / high: tertiles of the pooled training-period E3G of all participants

One model per participant and interval. Split (--split):
    days (default)  train on windows whose target day is in the first --train-days days of the interval, test on
                    later ones (same split as linear_temporal.py). Early stopping uses the last 20% of training
                    windows; fitting windows ending within 7 days before the first validation day are dropped so
                    no 7-day window spans both.
    preprocessing   use the split_by_time column of examples_index.csv (60 / 20 / 20 by date, 7-day gaps)
Reports participant-averaged metrics and metrics pooled over all test predictions.
Requires numpy, pandas, scikit-learn, xgboost.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore", category=UserWarning)

LH_SURGE = 15.0                                    # mIU/mL
E3G_LEVELS = ("low", "medium", "high")
MIN_DAYS_CORR = 5                                  # rows needed for a Pearson r (as CS230's within-person Spearman)
# task: (kind, column of y in graph_inputs.npz, unit)
TASKS = {
    "lh": ("regression", 0, "mIU/mL"),
    "e3g": ("regression", 1, "ng/mL"),
    "lh_surge": ("binary", 0, ""),
    "e3g_level": ("multiclass", 1, ""),
}
XGB_PARAMS = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  tree_method="hist", verbosity=0)
EARLY_STOPPING = 30
MIN_VAL = 3                                        # fewer observed validation labels: no early stopping
VAL_SHARE = 0.2                                    # days split: last 20% of training windows for early stopping


def parse_args() -> argparse.Namespace:
    """command-line options."""
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", type=Path, default=here.parent / "processing" / "output" / "cs224w_2022_only")
    p.add_argument("--output-dir", type=Path, default=here / "outputs")
    p.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    p.add_argument("--lh-surge", type=float, default=LH_SURGE, help="LH surge cutoff in mIU/mL (day is a surge if >=)")
    p.add_argument("--split", choices=["days", "preprocessing"], default="days")
    p.add_argument("--train-days", type=int, default=30,
                   help="days split: windows whose target day is in the first N days of the interval are training")
    p.add_argument("--gap-days", type=int, default=0,
                   help="days split: skip test windows ending within this many days after the training period "
                        "(6 makes train and test windows share no days)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-train", type=int, default=5, help="min observed training labels per task")
    p.add_argument("--min-test", type=int, default=5, help="min observed test labels per task")
    return p.parse_args()


# ---------------------------------------------------------------- inputs and labels (same in temporal/)

def load_inputs(folder: Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, list[str]]:
    """Flatten each [days, 8 modalities, 13 slots] window into one row; missing features become NaN.

    Preprocessing pads each modality to 13 slots (feature_names == "" for padding); those are dropped. The npz
    holds only wearable / CGM / diary inputs, so no hormone value or phase label leaks into X.
    """
    with np.load(folder / "graph_inputs.npz", allow_pickle=False) as data:
        values = data["node_features"].astype(np.float32)  # [n, days, 8, 13]
        present = data["feature_present"].astype(bool)     # same shape
        y = data["y"].astype(np.float64)                   # [n, 2] = log1p(LH), log1p(E3G); NaN = not measured
        names = data["feature_names"].astype(str)          # [8, 13]
    index = pd.read_csv(folder / "examples_index.csv", dtype={"id": str})
    n, days = values.shape[:2]
    if len(index) != n or y.shape != (n, 2) or present.shape != values.shape:
        raise ValueError("graph_inputs.npz and examples_index.csv do not describe the same examples")
    real = names != ""
    X = np.where(present, values, np.nan)[:, :, real].reshape(n, -1)
    offsets = range(-(days - 1), 1)                    # d-6 ... d0 (d0 = target day)
    return X, y, index, [f"d{t}_{f}" for t in offsets for f in names[real]]


def make_labels(task: str, y: np.ndarray, train: np.ndarray, lh_surge: float) -> tuple[np.ndarray, list[float]]:
    """Labels for one task (NaN where the hormone was not measured) and the cutoffs used, in original units.
    E3G tertile cutoffs come from the rows in `train` only, so no test information is used."""
    kind, col, _ = TASKS[task]
    z = y[:, col]
    obs = np.isfinite(z)
    if kind == "regression":
        return z, []
    if task == "lh_surge":
        cuts = [np.log1p(lh_surge)]
    else:
        cuts = list(np.quantile(z[train & obs], [1 / 3, 2 / 3]))
    labels = np.digitize(np.nan_to_num(z), cuts).astype(float)   # 0 below the first cut, 1 ... at or above
    labels[~obs] = np.nan
    return labels, [float(np.expm1(c)) for c in cuts]


# ---------------------------------------------------------------- models

def baseline_predict(kind: str, y_tr: np.ndarray, n: int, n_classes: int) -> np.ndarray:
    """Training median (regression, log space) or training class frequencies (classification)."""
    if kind == "regression":
        return np.full(n, np.median(y_tr))
    freq = np.bincount(y_tr.astype(int), minlength=n_classes) / len(y_tr)
    return np.tile(freq, (n, 1))


def xgb_predict(kind: str, X_tr, y_tr, X_va, y_va, X_te, n_classes: int, seed: int):
    """Fit XGBoost and predict X_te: log-space values (regression) or class probabilities [n, n_classes].
    Returns (predictions, fitted model or None)."""
    params = dict(XGB_PARAMS, random_state=seed)
    if kind == "regression":
        use_val = len(y_va) >= MIN_VAL
        model = XGBRegressor(objective="reg:squarederror", early_stopping_rounds=EARLY_STOPPING if use_val else None,
                             **params)
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)] if use_val else None, verbose=False)
        return model.predict(X_te), model

    classes = np.unique(y_tr).astype(int)
    probs = np.zeros((len(X_te), n_classes))
    if len(classes) < 2:                               # one class in training: predict it
        probs[:, classes[0]] = 1.0
        return probs, None
    remap = {c: i for i, c in enumerate(classes)}      # XGBoost needs labels 0..k-1
    yt = np.array([remap[int(c)] for c in y_tr])
    # drop validation rows whose class never appears in training
    keep = np.isin(y_va.astype(int), classes)
    yv = np.array([remap[int(c)] for c in y_va[keep]])
    use_val = len(yv) >= MIN_VAL
    if len(classes) == 2:
        # two classes: weight the positive class by negatives / positives to balance them
        pos = yt.sum()
        params.update(objective="binary:logistic", scale_pos_weight=(len(yt) - pos) / pos)
    else:
        params.update(objective="multi:softprob")
    model = XGBClassifier(early_stopping_rounds=EARLY_STOPPING if use_val else None, **params)
    model.fit(X_tr, yt, eval_set=[(X_va[keep], yv)] if use_val else None, verbose=False)
    probs[:, classes] = model.predict_proba(X_te)
    return probs, model


def prediction_rows(task: str, model_name: str, meta: pd.DataFrame, y_true: np.ndarray, pred: np.ndarray) -> pd.DataFrame:
    """One row per test example: y_true / y_pred in original units (regression) or class index, plus probabilities."""
    kind = TASKS[task][0]
    out = meta.assign(task=task, model=model_name)
    if kind == "regression":
        out["y_true"] = np.expm1(y_true)
        out["y_pred"] = np.maximum(np.expm1(pred), 0.0)
    elif kind == "binary":
        out["y_true"] = y_true.astype(int)
        out["p_surge"] = pred[:, 1]
        out["y_pred"] = (pred[:, 1] >= 0.5).astype(int)
    else:
        out["y_true"] = y_true.astype(int)
        out["y_pred"] = pred.argmax(axis=1)
        for k, name in enumerate(E3G_LEVELS):
            out[f"p_{name}"] = pred[:, k]
    return out


# ---------------------------------------------------------------- metrics (same in temporal/)

def score(task: str, g: pd.DataFrame) -> dict:
    """Regression: MAE in original units and Pearson r between predicted and measured log(1 + level); r needs
    >= MIN_DAYS_CORR rows and variation in both (NaN otherwise, e.g. for a constant prediction). Classification:
    accuracy."""
    kind = TASKS[task][0]
    yt, yp = g["y_true"].to_numpy(float), g["y_pred"].to_numpy(float)
    if kind != "regression":
        return {"accuracy": float(np.mean(yt == yp))}
    lt, lp = np.log1p(yt), np.log1p(yp)
    ok = len(yt) >= MIN_DAYS_CORR and np.ptp(lt) > 0 and np.ptp(lp) > 0
    return {"mae": float(np.mean(np.abs(yp - yt))), "pearson": float(np.corrcoef(lt, lp)[0, 1]) if ok else np.nan}


def evaluate(preds: pd.DataFrame, unit: str = "id") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-participant metrics (long format) and a summary: mean over participants and pooled over all rows."""
    per = []
    for (task, model, who), g in preds.groupby(["task", "model", unit], sort=False):
        per += [{"task": task, "model": model, unit: who, "n": len(g), "metric": m, "value": v}
                for m, v in score(task, g).items() if np.isfinite(v)]
    per = pd.DataFrame(per)
    summary = []
    for (task, model), g in preds.groupby(["task", "model"], sort=False):
        pooled = score(task, g)
        sub = per[(per.task == task) & (per.model == model)]
        for m, v in pooled.items():
            vals = sub.loc[sub.metric == m, "value"]
            summary.append({"task": task, "model": model, "metric": m, "participant_mean": vals.mean(),
                            "n_participants": len(vals), "pooled": v, "n_examples": len(g)})
    return per, pd.DataFrame(summary)


def print_summary(summary: pd.DataFrame, title: str) -> None:
    """print the participant mean and pooled value of each metric, per task and model."""
    print(f"\n=== {title} (participant mean | pooled over all test windows) ===")
    for task, g in summary.groupby("task", sort=False):
        unit = TASKS[task][2]
        for model, h in g.groupby("model", sort=False):
            cells = "  ".join(f"{r.metric}={r.participant_mean:.3f}|{r.pooled:.3f}" for r in h.itertuples())
            print(f"{task:10s} {model:9s} {cells}  {unit}  (participants={h.n_participants.max()})")


# ---------------------------------------------------------------- temporal split

def relative_days(index: pd.DataFrame, input_dir: Path) -> np.ndarray:
    """Day of each example's target day within its interval (1 = first day), as in linear_temporal.py.
    The interval starts at the first row of the preprocessing's daily table (the first diary day)."""
    suffix = input_dir.name.removeprefix("cs224w_")    # e.g. "2022_only" or "both_rounds"
    daily_path = input_dir.parent / f"daily_table_{suffix}.csv"
    if not daily_path.exists():
        raise FileNotFoundError(f"Temporal evaluation needs {daily_path} to find each interval's first day")
    daily = pd.read_csv(daily_path, usecols=["id", "study_interval", "day_in_study"], dtype={"id": str})
    starts = (daily.groupby(["id", "study_interval"], as_index=False)["day_in_study"].min()
              .rename(columns={"day_in_study": "start_day"}))
    merged = index[["id", "study_interval", "day_in_study"]].merge(
        starts, on=["id", "study_interval"], how="left", validate="many_to_one")
    if merged["start_day"].isna().any() or len(merged) != len(index):
        raise ValueError("Some examples have no interval start in the daily table")
    return (merged["day_in_study"] - merged["start_day"] + 1).to_numpy(dtype=int)


def split_rows(index: pd.DataFrame, rel_day: np.ndarray, args) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean train / validation / test masks over all examples. In the days split, validation is chosen
    later per participant and task (validation is all False here)."""
    if args.split == "preprocessing":
        s = index["split_by_time"].to_numpy(dtype=str)
        return s == "train", s == "validation", s == "test"
    train = rel_day <= args.train_days
    return train, np.zeros_like(train), rel_day > args.train_days + args.gap_days


def carve_validation(rows: np.ndarray, day: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Days split: the last VAL_SHARE of training rows (by date) for early stopping; fitting rows must end at
    least `window` days before the first validation day so no window has days of both."""
    rows = rows[np.argsort(day[rows], kind="stable")]
    n_val = int(round(len(rows) * VAL_SHARE))
    if n_val < MIN_VAL:
        return rows, rows[:0]
    val = rows[-n_val:]
    fit = rows[:-n_val]
    fit = fit[day[fit] <= day[val].min() - window]
    return (fit, val) if len(fit) else (rows, rows[:0])   # too few: fit on everything, no early stopping


def run_temporal(X, y, index, rel_day, feature_names, args):
    """fit XGBoost and the person's training baseline per participant and interval, and collect the outputs."""
    # window length in days, counted from the d-6 ... d0 prefixes of the feature names
    window = len({f.split("_", 1)[0] for f in feature_names})
    ids, intervals = index["id"].to_numpy(dtype=str), index["study_interval"].to_numpy()
    day = index["day_in_study"].to_numpy()
    meta = index[["id", "study_interval", "day_in_study"]]
    train_all, val_all, test_all = split_rows(index, rel_day, args)
    keys = sorted(set(zip(ids, intervals)), key=lambda k: ((0, int(k[0])) if k[0].isdigit() else (1, k[0]), k[1]))
    preds, cutoffs = [], {}
    importance = {t: np.zeros(len(feature_names)) for t in args.tasks}
    n_models = dict.fromkeys(args.tasks, 0)

    # labels and E3G tertile cutoffs from the pooled training rows of every participant (no test information)
    labels = {}
    for task in args.tasks:
        labels[task], cuts = make_labels(task, y, train_all, args.lh_surge)
        if task == "e3g_level":
            cutoffs = {"e3g_low_below": cuts[0], "e3g_high_from": cuts[1]}

    for pid, interval in keys:
        member = (ids == pid) & (intervals == interval)
        line = []
        for task in args.tasks:
            kind = TASKS[task][0]
            n_classes = {"binary": 2, "multiclass": len(E3G_LEVELS)}.get(kind, 0)
            lab = labels[task]
            obs = member & np.isfinite(lab)
            tr = np.flatnonzero(obs & train_all)
            te = np.flatnonzero(obs & test_all)
            # the preprocessing split has its own validation rows. the days split takes them from the end of training
            if args.split == "preprocessing":
                va = np.flatnonzero(obs & val_all)
                fit = tr
            else:
                fit, va = carve_validation(tr, day, window)
            if len(tr) < args.min_train or len(te) < args.min_test:
                continue
            base = baseline_predict(kind, lab[tr], len(te), n_classes)   # person's training median / frequencies
            pred, model = xgb_predict(kind, X[fit], lab[fit], X[va], lab[va], X[te], n_classes, args.seed)
            for name, p in (("baseline", base), ("xgb", pred)):
                preds.append(prediction_rows(task, name, meta.iloc[te], lab[te], p))
            if model is not None:
                importance[task] += model.feature_importances_
                n_models[task] += 1
            s = score(task, preds[-1])
            if s:
                k = next(iter(s))
                line.append(f"{task} {k}={s[k]:.3f}")
        if line:
            print(f"Temporal id={pid} interval={interval}: " + "  ".join(line))

    if not preds:
        raise RuntimeError("No participant-interval met the temporal split criteria")
    # average feature importance over the fitted models
    imp = pd.DataFrame([{"task": t, "feature": f, "importance": v / n_models[t]}
                        for t in args.tasks if n_models[t] for f, v in zip(feature_names, importance[t])])
    return pd.concat(preds, ignore_index=True), imp, cutoffs


def main() -> None:
    """load the inputs, run the temporal split, print the summary and write the output csv files."""
    args = parse_args()
    X, y, index, feature_names = load_inputs(args.input_dir)
    rel_day = relative_days(index, args.input_dir)
    print(f"Examples={len(X)} ({len({f.split('_', 1)[0] for f in feature_names})}-day windows)  "
          f"features={X.shape[1]}  participants={index.id.nunique()}  split={args.split}  "
          f"LH obs={np.isfinite(y[:, 0]).sum()}  E3G obs={np.isfinite(y[:, 1]).sum()}")
    preds, importance, cutoffs = run_temporal(X, y, index, rel_day, feature_names, args)
    per, summary = evaluate(preds)
    print_summary(summary, f"Temporal, {args.split} split")
    if cutoffs:
        print(f"\nE3G tertile cutoffs (ng/mL): low < {cutoffs['e3g_low_below']:.1f}, "
              f"high >= {cutoffs['e3g_high_from']:.1f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    files = {"xgb_predictions.csv": preds, "xgb_metrics.csv": per, "xgb_summary.csv": summary,
             "xgb_feature_importance.csv": importance, "xgb_e3g_cutoffs.csv": pd.DataFrame([cutoffs])}
    for name, df in files.items():
        df.to_csv(args.output_dir / name, index=False)
    print(f"\nWrote {', '.join(files)} to {args.output_dir}")
    for task, g in importance.groupby("task", sort=False):
        top = g.nlargest(5, "importance")
        print(f"Top features ({task}): " + ", ".join(f"{r.feature} {r.importance:.3f}" for r in top.itertuples()))


if __name__ == "__main__":
    main()
