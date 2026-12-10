"""Non-graph baselines from our CS230 project, run on exactly the CS224W splits, labels and test windows.

    python baselines/cs230_baselines.py          (from the repository root)

Inputs (processing/output/, not in git): cs224w_2022_only/graph_inputs.npz, cs224w_2022_only/examples_index.csv and
daily_table_2022_only.csv (processing/preprocess_cs224w.py), and baseline_inputs/cycle_day.csv
(baselines/build_baseline_inputs.py: `days_since_period`, the cycle day counted from period starts detected in the
flow diary, using only past days).

Baselines (definitions as in CS230 baselines/run_baselines.py):
  overall_median    regression: training median; classification: most common training class
  calendar          regression: median target on that cycle day (days since period start, capped at 38);
                    classification: class frequencies on that cycle day (shrunk toward the overall frequency,
                    m-estimate with m = 10), predicting argmax_c p(c | day) / p(c) so rare classes can be predicted.
                    Unseen or unknown cycle day -> overall
  person_median     temporal only: the person's training median / most common class
  person_calendar   temporal only: regression: person's median + (calendar - overall median);
                    classification: p(c | day) p(c | person) / p(c), predicted class as for the calendar
  linear            the window flattened to one row (each node's 13 values, 0 where missing, and the 13 observed
                    flags, real feature slots only), standardized; Ridge regression, or logistic regression with
                    balanced class weights. The penalty is chosen by 5-fold cross-validation grouped by participant
                    inside the training rows only
In LOSO the held-out person has no training days, so the person baselines do not exist there.

Splits, labels and test windows are copied from the model notebooks (gat_loso.ipynb, gat_temporal.ipynb):
  loso      each participant held out; training = the notebook's fitting participants (the same 8 validation
            participants are drawn with the same seed and excluded, so the E3G cutoffs are identical)
  days      training = each participant's first 30 days, test = later days (participants with < 5 labelled
            training or test windows left out)
  preprocessing   the split_by_time column of examples_index.csv (train / test)
Writes results/baselines_<setting>/predictions*.csv in the notebooks' format (scored by evaluation/evaluate_all.py).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "processing" / "output", ROOT / "results"
GRAPH = DATA / "cs224w_2022_only"
TASKS = ["lh", "e3g", "lh_surge", "e3g_level"]
TASK_INFO = {"lh": ("regression", 0), "e3g": ("regression", 1), "lh_surge": ("binary", 0), "e3g_level": ("multiclass", 1)}
LH_SURGE, SEED, N_VAL_SUBJECTS = 15.0, 42, 8
TRAIN_DAYS, MIN_TRAIN, MIN_TEST, MIN_TRAIN_LOSO = 30, 5, 5, 10
CYCLE_DAY_CAP, M_EST = 38, 10
E3G_LEVELS = ("low", "medium", "high")

with np.load(GRAPH / "graph_inputs.npz", allow_pickle=False) as d:
    Y = d["y"].astype(np.float64)                       # log1p(LH), log1p(E3G); NaN = not measured
    _v, _f, _names = d["node_features"].astype(np.float64), d["feature_present"].astype(bool), d["feature_names"]
_real = _names != ""                                    # [8 modalities, 13] real feature slots
_n = len(Y)
XFLAT = np.concatenate([np.where(_f, _v, 0.0)[:, :, _real].reshape(_n, -1),
                        _f[:, :, _real].reshape(_n, -1).astype(np.float64)], axis=1)
del _v, _f
ALPHAS, CS = np.logspace(-2, 4, 7), np.logspace(-4, 1, 6)
index = pd.read_csv(GRAPH / "examples_index.csv", dtype={"id": str})
ids = index["id"].to_numpy(dtype=str)

# cycle day of each window's target day (baselines/build_baseline_inputs.py)
cycle_day = pd.read_csv(DATA / "baseline_inputs" / "cycle_day.csv", dtype={"id": str})
CDAY = index.merge(cycle_day, on=["id", "study_interval", "day_in_study"], how="left", validate="one_to_one")
CDAY = np.minimum(CDAY.days_since_period.to_numpy(float), CYCLE_DAY_CAP)

# day 1 = first day of the participant's interval (as in the temporal notebooks)
start = (pd.read_csv(DATA / "daily_table_2022_only.csv", usecols=["id", "study_interval", "day_in_study"], dtype={"id": str})
         .groupby(["id", "study_interval"], as_index=False).day_in_study.min().rename(columns={"day_in_study": "start"}))
REL_DAY = (index.merge(start, on=["id", "study_interval"], how="left").eval("day_in_study - start + 1")).to_numpy()


def make_labels(task, train_mask):
    """Labels as in the notebooks: log values (regression), surge (LH >= 15) or E3G tertiles of the training rows."""
    kind, col = TASK_INFO[task]
    z = Y[:, col]
    obs = np.isfinite(z)
    if kind == "regression":
        return z, []
    cuts = [np.log1p(LH_SURGE)] if task == "lh_surge" else list(np.quantile(z[train_mask & obs], [1 / 3, 2 / 3]))
    labels = np.digitize(np.nan_to_num(z), cuts).astype(float)
    labels[~obs] = np.nan
    return labels, [float(np.expm1(c)) for c in cuts]


def class_probs_by(groups, y, k, prior, rows_groups):
    """Class frequencies per group, shrunk toward the overall frequency (m-estimate), looked up for rows_groups."""
    counts = pd.crosstab(groups, y.astype(int)).reindex(columns=range(k), fill_value=0)
    prob = (counts + M_EST * prior).div(counts.sum(axis=1) + M_EST, axis=0)
    out = prob.reindex(rows_groups).to_numpy()
    return np.where(np.isnan(out), prior, out)


def fit_predict(task, labels, train, test, personal):
    """Baseline predictions for the test rows: {name: log-scale values (regression) or class probabilities}."""
    kind = TASK_INFO[task][0]
    k = 1 if kind == "regression" else (2 if kind == "binary" else 3)
    # the calendar baselines can only learn from training rows whose cycle day is known
    have = train & np.isfinite(CDAY)
    out = {"linear": fit_linear(kind, labels, train, test)}
    if kind == "regression":
        overall = float(np.median(labels[train]))
        prof = pd.Series(labels[have]).groupby(CDAY[have]).median()
        cal = pd.Series(CDAY[test]).map(prof).fillna(overall).to_numpy()
        out["overall_median"], out["calendar"] = np.full(test.sum(), overall), cal
        if personal:
            per = pd.Series(labels[train]).groupby(ids[train]).median()
            pm = pd.Series(ids[test]).map(per).fillna(overall).to_numpy()
            out["person_median"], out["person_calendar"] = pm, pm + (cal - overall)
        return out, k
    y = labels[train].astype(int)
    prior = np.bincount(y, minlength=k) / len(y)
    onehot = lambda c: np.eye(k)[np.full(test.sum(), c)]
    out["overall_median"] = onehot(int(prior.argmax()))
    p_day = class_probs_by(CDAY[have], labels[have], k, prior, CDAY[test])
    out["calendar"] = p_day
    if personal:
        p_person = class_probs_by(ids[train], labels[train], k, prior, ids[test])
        mode = pd.Series(y).groupby(ids[train]).agg(lambda s: s.mode().iloc[0])
        out["person_median"] = np.eye(k)[pd.Series(ids[test]).map(mode).fillna(prior.argmax()).astype(int).to_numpy()]
        comb = p_day * p_person / np.maximum(prior, 1e-9)
        out["person_calendar"] = comb / comb.sum(1, keepdims=True)
    return out, k


def fit_linear(kind, labels, train, test):
    """Ridge (log scale) or balanced logistic regression on the flattened window; penalty by participant-grouped CV."""
    Xtr, ytr, groups = XFLAT[train], labels[train], ids[train]
    splits = list(GroupKFold(n_splits=min(5, len(np.unique(groups)))).split(Xtr, ytr, groups))
    if kind == "regression":
        pipe, grid, scoring = make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": ALPHAS}, "neg_mean_squared_error"
    else:
        pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
        grid, scoring = {"logisticregression__C": CS}, "balanced_accuracy"
    model = GridSearchCV(pipe, grid, cv=splits, scoring=scoring, n_jobs=-1).fit(Xtr, ytr.astype(int) if kind != "regression" else ytr)
    return model.predict(XFLAT[test]) if kind == "regression" else model.predict_proba(XFLAT[test])


def rows_table(task, model, test_idx, labels, pred, cuts, prior=None):
    """Prediction rows in the notebooks' format. Calendar-type classifiers pick argmax p(c) / p(c)."""
    kind = TASK_INFO[task][0]
    out = index.iloc[test_idx][["id", "study_interval", "day_in_study"]].reset_index(drop=True)
    out["task"], out["model"] = task, model
    yt = labels[test_idx]
    if kind == "regression":
        out["y_true"], out["y_pred"] = np.expm1(yt), np.maximum(np.expm1(pred), 0.0)
    else:
        rule = pred / np.maximum(prior, 1e-9) if model in ("calendar", "person_calendar") else pred
        out["y_true"], out["y_pred"] = yt.astype(int), rule.argmax(1)
        if kind == "binary":
            out["p_surge"] = pred[:, 1]
        else:
            for c, name in enumerate(E3G_LEVELS):
                out[f"p_{name}"] = pred[:, c]
    out["cutoffs"] = ";".join(f"{c:.2f}" for c in cuts)
    return out


def run_loso():
    """leave one participant out (same validation participants as the notebooks) and write predictions.csv."""
    subjects = np.array(sorted(np.unique(ids), key=lambda s: (0, int(s)) if s.isdigit() else (1, s)))
    rng = np.random.default_rng(SEED)                   # same draws, in the same order, as the notebooks
    val_ids = {pid: rng.choice(subjects[subjects != pid], size=min(N_VAL_SUBJECTS, max(1, (len(subjects) - 1) // 5)),
                               replace=False) for pid in subjects}
    rows = []
    for pid in subjects:
        # training rows: everyone except the held-out person and their validation participants
        fit_rows = ~np.isin(ids, val_ids[pid]) & (ids != pid)
        for task in TASKS:
            labels, cuts = make_labels(task, fit_rows)
            obs = np.isfinite(labels)
            train, test = fit_rows & obs, (ids == pid) & obs
            if train.sum() < MIN_TRAIN_LOSO or test.sum() == 0:
                continue
            preds, k = fit_predict(task, labels, train, test, personal=False)
            prior = None if k == 1 else np.bincount(labels[train].astype(int), minlength=k) / train.sum()
            rows += [rows_table(task, m, np.flatnonzero(test), labels, p, cuts, prior) for m, p in preds.items()]
    d = OUT / "baselines_loso"
    d.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(d / "predictions.csv", index=False)


def run_temporal():
    """train on earlier days and test on later days, for both temporal splits, and write predictions_<split>.csv."""
    d = OUT / "baselines_temporal"
    d.mkdir(parents=True, exist_ok=True)
    for split in ["days", "preprocessing"]:
        if split == "preprocessing":
            s = index["split_by_time"].to_numpy(dtype=str)
            train_rows, test_rows = s == "train", s == "test"
        else:
            train_rows, test_rows = REL_DAY <= TRAIN_DAYS, REL_DAY > TRAIN_DAYS
        rows = []
        for task in TASKS:
            labels, cuts = make_labels(task, train_rows)
            obs = np.isfinite(labels)
            # keep only participants with enough labelled windows on both sides of the split
            n_tr = pd.Series(train_rows & obs).groupby(ids).sum()
            n_te = pd.Series(test_rows & obs).groupby(ids).sum()
            keep = np.isin(ids, n_tr.index[(n_tr >= MIN_TRAIN) & (n_te >= MIN_TEST)])
            train, test = train_rows & obs & keep, test_rows & obs & keep
            preds, k = fit_predict(task, labels, train, test, personal=True)
            prior = None if k == 1 else np.bincount(labels[train].astype(int), minlength=k) / train.sum()
            rows += [rows_table(task, m, np.flatnonzero(test), labels, p, cuts, prior) for m, p in preds.items()]
        pd.concat(rows, ignore_index=True).to_csv(d / f"predictions_{split}.csv", index=False)


if __name__ == "__main__":
    run_loso()
    run_temporal()
    print("baselines written to", OUT)
