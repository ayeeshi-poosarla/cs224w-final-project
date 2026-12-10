"""Build the two extra inputs the baselines need, from the output of processing/preprocess_cs224w.py.

    python baselines/build_baseline_inputs.py          (from the repository root, after preprocess_cs224w.py)

Reads processing/output/daily_table_2022_only.csv and processing/output/cs224w_2022_only/examples_index.csv.
Writes processing/output/baseline_inputs/:
  cycle_day.csv            id, study_interval, day_in_study, days_since_period: days since the last period start
                           detected in the flow diary (past days only; NaN before the first start seen). Used by the
                           calendar baselines.
  cnn_gru_windows_7d.npz   x [examples, 7 days, 60 channels], channels: the 29 daily features (sensors z-scored per
                           participant on earlier days, forward-filled for up to 2 days; diary items / scale maximum),
                           days since period / 38 (capped), and an observed flag for each of those 30. Same examples
                           in the same order as examples_index.csv. Used by the CNN and GRU baselines.
These are the inputs of our CS230 project's models (same cleaning, same rules), rebuilt here so the baselines can be
reproduced from this repository alone.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "processing" / "output"
DAYS = 7
CYCLE_DAY_CAP = 38            # cycle days above 38 are treated as 38
PERIOD_FLOW_MIN = 2           # flow >= 2 ("Light") counts as bleeding
PERIOD_FREE_DAYS = 2          # days of flow 0-1 needed before a new period
PERIOD_MAX_DAYS = 10          # bleeding within 10 days of a start belongs to the same period
PR = ["id", "study_interval"]

# reuse the scaling functions and feature lists of the shared preprocessing, so nothing can drift
_spec = importlib.util.spec_from_file_location("preprocess_cs224w", ROOT / "processing" / "preprocess_cs224w.py")
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)


def period_starts(flow):
    """A period starts on a day with flow >= 2 when the previous 2 days have flow 0-1 and the previous start is more
    than 10 days earlier."""
    f = flow.to_numpy(float)
    start = np.zeros(len(f), bool)
    last = -10 ** 6
    for i in range(len(f)):
        if not f[i] >= PERIOD_FLOW_MIN:
            continue
        if (f[max(0, i - PERIOD_FREE_DAYS):i] >= PERIOD_FLOW_MIN).any():
            continue                                  # bleeding continues
        if i - last <= PERIOD_MAX_DAYS:
            continue                                  # a pause within the same period
        start[i] = True
        last = i
    return start


def add_cycle_day(t):
    """Add days_since_period to the daily table (one participant-interval at a time, days in order)."""
    parts = []
    for _, g in t.groupby(PR):
        g = g.sort_values("day_in_study").copy()
        start = period_starts(g.diary_flow_volume)
        last = pd.Series(np.where(start, g.day_in_study, np.nan), index=g.index).ffill()
        g["days_since_period"] = g.day_in_study - last
        parts.append(g)
    return pd.concat(parts)


def windows(t):
    """One 7-day window per hormone day, in (id, day_in_study) order, with days before the record padded as unobserved."""
    feats = list(pp.MODALITY)
    sensor = [f for f in feats if pp.SOURCE[pp.MODALITY[f]] != "diary"]
    diary = [f for f in feats if pp.SOURCE[pp.MODALITY[f]] == "diary"]
    X, keys = [], []
    for (pid, _), part in t.groupby(PR):
        part = part.sort_values("day_in_study").reset_index(drop=True)
        assert (np.diff(part.day_in_study) == 1).all(), "the daily table must have one row per consecutive day"
        # scale as the shared preprocessing does, and record what was observed before forward-filling
        v = pd.concat([pp.scaled(part, sensor), pp.diary_scaled(part, diary)], axis=1)[feats]
        observed = v.notna().to_numpy()
        v[sensor] = v[sensor].ffill(limit=pp.FILL_DAYS)
        values = v.fillna(0).to_numpy(np.float32)
        dsp = part.days_since_period.to_numpy(float)
        dsp_obs = np.isfinite(dsp)
        dsp_val = np.where(dsp_obs, np.minimum(dsp, CYCLE_DAY_CAP) / CYCLE_DAY_CAP, 0).astype(np.float32)
        full = np.column_stack([values, dsp_val, observed.astype(np.float32), dsp_obs.astype(np.float32)])
        # pad 6 empty days in front so the window for row j covers days j-6 to j, even at the start of the record
        full = np.vstack([np.zeros((DAYS - 1, full.shape[1]), np.float32), full])
        for j in np.flatnonzero(part.lh.notna().to_numpy() | part.estrogen.notna().to_numpy()):
            X.append(full[j:j + DAYS])
            keys.append((pid, int(part.day_in_study[j])))
    channels = feats + ["days_since_period"] + [f"observed_{f}" for f in feats] + ["observed_days_since_period"]
    return np.stack(X), keys, channels


def main():
    """build cycle_day.csv and cnn_gru_windows_7d.npz from the preprocessing outputs."""
    t = pd.read_csv(OUTPUT / "daily_table_2022_only.csv", dtype={"id": str})
    index = pd.read_csv(OUTPUT / "cs224w_2022_only" / "examples_index.csv", dtype={"id": str})
    out = OUTPUT / "baseline_inputs"
    out.mkdir(exist_ok=True)

    t = add_cycle_day(t)
    t[PR + ["day_in_study", "days_since_period"]].to_csv(out / "cycle_day.csv", index=False)

    X, keys, channels = windows(t)
    by_key = {k: i for i, k in enumerate(keys)}
    order = [by_key[(pid, int(d))] for pid, d in zip(index.id, index.day_in_study)]    # match examples_index.csv
    X = X[order]
    np.savez_compressed(out / "cnn_gru_windows_7d.npz", x=X, channels=np.array(channels))
    known = np.isfinite(index.merge(t, on=PR + ["day_in_study"], how="left").days_since_period).mean()
    print(f"cycle_day.csv: {len(t):,} days; cycle day known for {known:.0%} of examples")
    print(f"cnn_gru_windows_7d.npz: x {X.shape} (examples x days x channels)")


if __name__ == "__main__":
    main()
