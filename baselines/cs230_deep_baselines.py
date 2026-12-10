"""The deep sequence models of our CS230 project (1D CNN and GRU, each with and without modality dropout), trained on
exactly the CS224W splits, labels and test windows, as non-graph deep baselines for the graph models.

    python baselines/cs230_deep_baselines.py [--settings loso days preprocessing] [--seeds 3]   (from the repo root)

Input: processing/output/baseline_inputs/cnn_gru_windows_7d.npz (baselines/build_baseline_inputs.py), the CS230
project's 7-day model inputs for the same 3,472 examples in the same order
(60 channels: 29 daily features and days since the last period start, each with an observed flag; Fitbit and glucose
z-scored per participant on earlier days and forward-filled for up to 2 days, as in CS230). The architectures, losses
and modality dropout are the CS230 code (baselines/sequence_models.py). Hyperparameters are fixed at the values
chosen most often by the CS230 tuning (no new tuning): CNN 32 channels, dropout 0.3, no weight decay, modality dropout
p = 0.2; GRU 16 hidden units, dropout 0.3, weight decay 1e-4, p = 0.3; Adam, learning rate 2e-3, batch 128,
early stopping with patience 10.

Protocol, as in the graph notebooks: LOSO early-stops on the same 8 validation participants; the 30-day temporal split
early-stops on the last 6 training days and then refits on all 30 days for the chosen number of epochs; the 60/20/20
split early-stops on its validation part. Regression targets are standardized on the fitting rows; classes use
class-weighted cross-entropy (w_c = N / (k N_c)), as in CS230. Predictions are averaged over seeds (CS230: 3).
Writes results/cs230_deep_<setting>/predictions*.csv (resumable: finished pieces are kept in parts/).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cs230_baselines as B                     # noqa: E402  splits, labels and output format shared with the baselines
from sequence_models import fit, modality_groups, predict  # noqa: E402

torch.set_num_threads(4)
MODELS = {"cnn": ("cnn", 0.0), "cnn_md": ("cnn", 0.2), "gru": ("gru", 0.0), "gru_md": ("gru", 0.3)}
SETTINGS = {"cnn": {"channels": 32, "dropout": 0.3, "weight_decay": 0.0},
            "gru": {"hidden": 16, "dropout": 0.3, "weight_decay": 1e-4}}
MAX_EPOCHS, VAL_DAYS = 200, 6

z = np.load(B.DATA / "baseline_inputs" / "cnn_gru_windows_7d.npz", allow_pickle=False)
X = np.nan_to_num(z["x"].astype(np.float32))
GROUPS = modality_groups([str(c) for c in z["channels"]])
assert len(X) == len(B.index)


def train_predict(task, labels, fit_rows, val_rows, test_rows, refit_rows, model_name, seed):
    """One model: early stopping on val_rows (then optional refit on refit_rows for that many epochs); test predictions."""
    kind = B.TASK_INFO[task][0]
    arch, md_p = MODELS[model_name]
    task_kind = "regression" if kind == "regression" else "classification"
    k = 1 if kind == "regression" else (2 if kind == "binary" else 3)
    y = labels.copy()
    mu, sd = 0.0, 1.0
    if kind == "regression":
        mu, sd = float(np.mean(labels[fit_rows])), float(np.std(labels[fit_rows])) + 1e-6
        y = (labels - mu) / sd
    # class weights w_c = N / (k N_c), counted on the rows the final model is trained on
    cw = None
    if kind != "regression":
        counts = np.bincount(labels[refit_rows if refit_rows is not None else fit_rows].astype(int), minlength=k)
        cw = torch.tensor(counts.sum() / (k * np.maximum(counts, 1)), dtype=torch.float32)
    # the first fit finds the best epoch by early stopping. then train again from scratch for that many epochs
    _, best_epoch, _ = fit(X[fit_rows], y[fit_rows], arch, task_kind, k, SETTINGS[arch], GROUPS, seed, MAX_EPOCHS,
                           validation=(X[val_rows], y[val_rows]), md_p=md_p, class_weights=cw)
    model, _, _ = fit(X[refit_rows if refit_rows is not None else fit_rows],
                      y[refit_rows if refit_rows is not None else fit_rows], arch, task_kind, k, SETTINGS[arch],
                      GROUPS, seed, best_epoch, md_p=md_p, class_weights=cw)
    pred, prob = predict(model, X[test_rows], task_kind)
    return pred * sd + mu if kind == "regression" else prob


def pieces(setting):
    """(piece name, task, fit, val, test, refit) for every fit of a setting, with the notebooks' row selections."""
    out = []
    if setting == "loso":
        subjects = np.array(sorted(np.unique(B.ids), key=lambda s: (0, int(s)) if s.isdigit() else (1, s)))
        rng = np.random.default_rng(B.SEED)
        val_ids = {pid: rng.choice(subjects[subjects != pid], size=min(B.N_VAL_SUBJECTS, max(1, (len(subjects) - 1) // 5)),
                                   replace=False) for pid in subjects}
        for pid in subjects:
            fit_rows = ~np.isin(B.ids, val_ids[pid]) & (B.ids != pid)
            for task in B.TASKS:
                labels, cuts = B.make_labels(task, fit_rows)
                obs = np.isfinite(labels)
                f, v, t = fit_rows & obs, np.isin(B.ids, val_ids[pid]) & obs, (B.ids == pid) & obs
                if f.sum() >= B.MIN_TRAIN_LOSO and t.sum() > 0:
                    out.append((f"{task}_{pid}", task, labels, cuts, f, v, t, None))
        return out
    if setting == "preprocessing":
        s = B.index["split_by_time"].to_numpy(dtype=str)
        fit_rows, val_rows, train_rows, test_rows = s == "train", s == "validation", s == "train", s == "test"
    else:
        # days split: validate on the last 6 training days, and fit only on windows ending 7+ days before them
        # so no day is in both a fitting and a validation window
        val_start = B.TRAIN_DAYS - VAL_DAYS + 1
        train_rows = B.REL_DAY <= B.TRAIN_DAYS
        fit_rows, val_rows, test_rows = B.REL_DAY <= val_start - 7, train_rows & (B.REL_DAY >= val_start), B.REL_DAY > B.TRAIN_DAYS
    for task in B.TASKS:
        labels, cuts = B.make_labels(task, train_rows)
        obs = np.isfinite(labels)
        n_tr = pd.Series(train_rows & obs).groupby(B.ids).sum()
        n_te = pd.Series(test_rows & obs).groupby(B.ids).sum()
        keep = np.isin(B.ids, n_tr.index[(n_tr >= B.MIN_TRAIN) & (n_te >= B.MIN_TEST)])
        f, v, tr, t = (m & obs & keep for m in (fit_rows, val_rows, train_rows, test_rows))
        out.append((f"{task}_{setting}", task, labels, cuts, f, v, t, tr if setting == "days" else None))
    return out


def main():
    """train every model and piece not yet in parts/, then merge the parts into one predictions file per setting."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", default=["days", "preprocessing", "loso"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    a = ap.parse_args()
    for setting in a.settings:
        d = B.OUT / f"cs230_deep_{'loso' if setting == 'loso' else 'temporal'}"
        parts = d / "parts"
        parts.mkdir(parents=True, exist_ok=True)
        todo = pieces(setting)
        for n, (name, task, labels, cuts, f, v, t, refit) in enumerate(todo, 1):
            for m in a.models:
                path = parts / f"{m}_{name}.csv"
                if path.exists():
                    continue
                preds = np.mean([train_predict(task, labels, f, v, t, refit, m, seed) for seed in range(a.seeds)], 0)
                prior = None if B.TASK_INFO[task][0] == "regression" else np.bincount(labels[f].astype(int)) / f.sum()
                B.rows_table(task, m, np.flatnonzero(t), labels, preds, cuts, prior).to_csv(path, index=False)
            print(f"{setting} {n}/{len(todo)} {name}", flush=True)
        files = sorted(parts.glob("*.csv"))
        if setting == "loso":
            pd.concat([pd.read_csv(p, dtype={"id": str}) for p in files if not p.stem.endswith(("_days", "_preprocessing"))],
                      ignore_index=True).to_csv(d / "predictions.csv", index=False)
        else:
            pd.concat([pd.read_csv(p, dtype={"id": str}) for p in files if p.stem.endswith(f"_{setting}")],
                      ignore_index=True).to_csv(d / f"predictions_{setting}.csv", index=False)


if __name__ == "__main__":
    main()
