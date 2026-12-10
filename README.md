# Predicting menstrual hormone levels from wearable data with graph neural networks

CS224W (Fall 2026) final project code. Each example is a 7-day window of Fitbit, glucose and symptom-diary data
built as a graph (one node per modality per day). The models predict urinary LH and E3G on the window's last day:
regression of both hormones, LH surge detection and E3G low / medium / high classification.

## Data

[mcPHASES v1.0.0](https://physionet.org/content/mcphases/) on PhysioNet (credentialed access). No participant data
is in this repository: processed inputs and per-window predictions are gitignored.

## Layout

| Folder | Contents |
|---|---|
| `processing/` | `preprocess_cs224w.py`: raw mcPHASES files to graph inputs (`graph_inputs.npz`, `examples_index.csv`); `data_processing.ipynb` walks through the same steps; `figures/` |
| `loso/` | Leave-one-subject-out experiments: GCN, RGCN, GAT, GPS notebooks (Colab, GPU), linear and XGBoost scripts |
| `temporal/` | The same models on the temporal splits (first 30 days per participant; 60/20/20 by time) |
| `baselines/` | Non-graph baselines on exactly the same splits, labels and test windows: overall and person median, cycle-day calendar, personalized calendar, Ridge / logistic regression (`cs230_baselines.py`), and the CS230 1D CNN and GRU with and without modality dropout (`cs230_deep_baselines.py`, `sequence_models.py`) |
| `evaluation/` | `evaluate_all.py`: scores every model and baseline the same way (MAE, within-participant Pearson r, balanced accuracy, AUROC, participant-bootstrap 95% CIs) |
| `results/` | Per-model metrics and settings; `comparison_v2*.csv` / `comparison_v2.md`: all models and baselines side by side |
| `blog/` | Figure scripts (`make_figures.py`, `make_intro_figures.py`) and `figures/` |

## Reproducing

```bash
# 1. preprocessing (numpy, pandas)
python processing/preprocess_cs224w.py --data-dir /path/to/mcphases-1.0.0
# 2. graph models: run the notebooks in loso/ and temporal/ on Colab; each writes results/<model>_<split>/
# 3. baselines and scoring (from the repo root; copy the processed files into data/ first)
python baselines/cs230_baselines.py
python baselines/cs230_deep_baselines.py
python evaluation/evaluate_all.py --tag _v2
```

`baselines/` also reads two files from our CS230 project's run of the same preprocessing: `data/daily_table_cs230.csv`
(adds days since the last period start) and `data/cs230_windows_7d.npz` (the CS230 model inputs).
Parts of the preprocessing and the CNN / GRU baselines are shared with our CS230 project.
