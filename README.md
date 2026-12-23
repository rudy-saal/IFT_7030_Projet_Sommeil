# REM Sleep Detection: Channel Comparison and Cross-Population Generalization on Sleep-EDF Expanded

**IFT-7030 — Machine Learning for Signal Processing · Université Laval**

Rudy Saal · Louis Barbonet · Mathieu-Jacques Daneault

A full technical report (French) and a shorter ICASSP-format conference paper covering the primary experiment are submitted separately alongside this repository.

We compare how input channel selection (EEG-only, EOG-only, EEG+EOG) and model architecture affect binary REM-vs-non-REM detection on [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/), and how well models trained on healthy subjects (Sleep Cassette) transfer to a sedated cohort (Sleep Telemetry, placebo/temazepam) and to a fully external clinical dataset (DCSM) without retraining.

Seven model families are compared: logistic regression, random forest, XGBoost, a 1D CNN, [AttnSleep](https://github.com/emadeldeen24/AttnSleep), [TinySleepNet](https://github.com/akaraspt/tinysleepnet), and an adapted [Mamba](https://arxiv.org/abs/2412.15947)-based sequence model.

---

## Repository Structure

```
├── src/sleep_rem/            # Installable package — the actual pipeline
│   ├── data/                 # EDF/DCSM parsing, subject splits, channel composition, normalization
│   ├── features/             # Classical feature extraction (Welch band power, Hjorth parameters)
│   ├── models/                # Model factories: classical.py, xgboost_model.py, cnn1d.py,
│   │                           attnsleep/, tinysleepnet.py, mamba_sleep.py, registry.py
│   ├── training/              # Shared torch/classical training loops
│   └── evaluation/            # Metrics (macro-F1, REM precision/recall, Cohen's kappa)
│
├── configs/                   # 3 independent, composable axes
│   ├── data/                  # Dataset composition (sc.yaml, st_placebo.yaml, sc_plus_st.yaml, ...)
│   ├── channels/               # Channel selection (eeg_only.yaml, eog_only.yaml, eeg_eog.yaml)
│   ├── model/                  # Model + hyperparameters (one YAML per registry entry)
│   └── paths.example.yaml     # Copy to paths.local.yaml and point at your local dataset copy
│
├── scripts/                    # One script per experiment/analysis (numbered = chronological)
│   ├── preprocess.py                       # Build the local EDF cache (run this first)
│   ├── run_experiment.py                   # Single entry point: train/eval one (model, channels, split)
│   ├── run_all_experiments.sh              # Full primary grid (5 models x 3 channels x 3 eval sets)
│   ├── 07_placebo_temazepam_paired_test.py # Paired statistical test, ST-placebo vs ST-temazepam
│   ├── 08_wake_trim_sensitivity.py         # Sensitivity analysis on the Wake-trim buffer (15/30/60 min)
│   ├── 09_sc_plus_st_experiment.py         # Combined SC+ST training vs SC-only baseline
│   ├── 10_fetch_dcsm_subset.py             # Download a 30-subject DCSM subset
│   ├── 11_evaluate_on_dcsm.py              # Zero-shot evaluation on DCSM
│   ├── 12_train_tinysleepnet.py            # TinySleepNet training/eval (dedicated: stateful sequence batching)
│   ├── 13_train_mamba_sleep.py             # Mamba training/eval (dedicated: WSL2/Linux only, see below)
│   ├── 14_multi_seed_grid.py               # Repeats the full grid over multiple seeds
│   ├── 15_multi_seed_summary.py            # Aggregates multi-seed runs into mean +/- std
│   └── 04_generate_report_figures.py       # Regenerates every figure/table used in the report
│
├── tests/                      # pytest suite (synthetic fixtures; a few require the real cache)
├── results/                     # comparison_table.csv (tracked) + figures/ (tracked) + runs*/ (gitignored)
├── doc/                          # Project documentation
└── notebooks/                   # Exploratory data analysis
```

---

## Environment Setup

Requires **Python 3.10**.

```bash
py -3.10 -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate      # Linux/macOS

pip install -r requirements.txt
pip install -e .                 # installs src/sleep_rem in editable mode
```

`torch` is intentionally **not pinned** in `requirements.txt` — install the CPU or CUDA build that matches your hardware, e.g.:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126   # CUDA 12.6 (RTX 2080 Ti and similar)
```

**Mamba only** (`scripts/13_train_mamba_sleep.py`, `scripts/14_multi_seed_grid.py --models mamba`): `mamba_ssm` has no official Windows build and requires Linux (we used WSL2, Ubuntu 22.04+, glibc 2.32+). See the module docstring in `scripts/13_train_mamba_sleep.py` for the exact WSL2 setup (a separate `uv`-managed virtual environment with prebuilt `causal-conv1d`/`mamba_ssm` wheels). Every other model runs natively on Windows/Linux/macOS.

**Validate your setup**:

```bash
pytest
```

A handful of tests load real EDF samples from the raw dataset (via `configs/paths.local.yaml`, see below) — these are skipped automatically (`pytest.skip`) if that file doesn't exist yet or points at a path that isn't there, so the suite still runs cleanly before you've downloaded anything.

---

## Data Preparation

### Sleep-EDF Expanded (primary dataset)

1. Download the dataset yourself from [PhysioNet](https://physionet.org/content/sleep-edfx/1.0.0/) (~8.2 GB, not included in this repo).
2. Copy `configs/paths.example.yaml` to `configs/paths.local.yaml` (gitignored) and point `dataset_root` at your extracted copy.
3. Build the local cache:

```bash
python scripts/preprocess.py
```

This parses all 197 recordings into 30-second epochs, applies the Wake-trim buffer, and writes `data/processed/*.npz` (~3.4 GB, gitignored — build it once per machine) plus `data/metadata/recordings.parquet` (subject-level train/val/test splits; already tracked in git, regenerated for consistency).

### DCSM (external generalization dataset, optional)

Only needed to reproduce the DCSM zero-shot generalization experiment (`scripts/11_evaluate_on_dcsm.py`):

```bash
python scripts/10_fetch_dcsm_subset.py --n-subjects 30
```

Downloads a 30-subject subset (~30 GB) directly from the dataset's file server (no `u-time`/`psg_utils`/TensorFlow dependency). Resumable — files already present with a valid checksum are skipped.

---

## Results

Primary protocol: each of the five core models (logistic regression, random forest, XGBoost, CNN1D, AttnSleep) is trained on the Sleep Cassette (SC) training split for each of the three channel configurations, then evaluated on held-out SC subjects and, without any retraining, on Sleep Telemetry (ST) placebo and temazepam recordings. Full numbers for all 45 combinations are in `results/comparison_table.csv`; figures/tables are regenerated by `scripts/04_generate_report_figures.py` into `results/figures/{fr,en}/`.

**In-distribution performance (macro-F1, held-out SC-test):**

| Model | EEG only | EOG only | EEG+EOG |
|---|---|---|---|
| Logistic Regression | 0.615 | 0.619 | 0.677 |
| Random Forest | 0.684 | 0.736 | 0.776 |
| XGBoost | 0.773 | 0.730 | 0.807 |
| CNN1D | 0.831 | 0.803 | **0.853** |
| AttnSleep | 0.821 | 0.826 | 0.846 |

Combined EEG+EOG yields the highest macro-F1 for every one of the five models on SC-test; CNN1D and AttnSleep are the strongest overall (~0.85).

**Cross-cohort generalization (macro-F1, EEG+EOG, no retraining on ST):**

| Model | SC-test | ST-placebo | ST-temazepam |
|---|---|---|---|
| Logistic Regression | 0.677 | 0.652 | 0.714 |
| Random Forest | 0.776 | 0.512 | 0.497 |
| XGBoost | 0.807 | 0.765 | 0.742 |
| CNN1D | 0.853 | 0.611 | 0.613 |
| AttnSleep | 0.846 | 0.730 | 0.744 |

The in-distribution channel advantage does **not** transfer uniformly: Random Forest and CNN1D, best on SC-test with EEG+EOG, generalize considerably worse than their EEG-only configuration on ST (see the conference paper for the full channel-wise breakdown and discussion).

**Supplementary findings** (same pipeline, extended scope):
- Combined SC+ST training (adding 11 of the 22 ST subjects) largely restores cross-cohort performance for the most affected models (e.g. Random Forest's held-out ST macro-F1 rises from ~0.51 to ~0.86).
- TinySleepNet (0.901, SC-test/EEG+EOG) and Mamba (0.893, SC-test/EEG-only) outperform the five core models in distribution, but both collapse on DCSM, a fully external dataset (CNN1D: 0.767 vs. TinySleepNet: 0.507 on the same 30-subject DCSM subset).
- A 5-seed repetition of the full grid (`results/multi_seed_grid.csv`, `results/multi_seed_summary.csv`) shows that run-to-run variance differs sharply by model: logistic regression and XGBoost are exactly deterministic (std = 0.000) under this pipeline, while TinySleepNet/Mamba's ST-generalization metrics vary by up to 0.14 macro-F1 across seeds.

---

## Reproducing Results (Training & Evaluation)

> **Note on exact reproducibility.** `scripts/run_experiment.py` does not expose a `--seed` flag, so a single run of a torch-family model (CNN1D, AttnSleep) will not reproduce the exact macro-F1 values above bit-for-bit — only the classical models (logistic regression, XGBoost, and effectively random forest) are deterministic under this pipeline. The expected run-to-run spread for each (model, channels, eval set) combination is quantified in `results/multi_seed_summary.csv` (see **Supplementary analyses** below); differences within that range are expected, not a bug.

### Single run

`scripts/run_experiment.py` is the common entry point for every classical/torch model (logistic regression, random forest, XGBoost, CNN1D, AttnSleep). It trains (or loads an existing checkpoint for the exact same configuration) and appends one row per `--eval-on` target to `results/comparison_table.csv`:

```bash
python scripts/run_experiment.py \
  --model attnsleep --channels eeg_eog \
  --train-on sc --eval-on sc,st_placebo,st_temazepam
```

- `--model`: any file name under `configs/model/` (without `.yaml`)
- `--channels`: `eeg_only` | `eog_only` | `eeg_eog`
- `--train-on` / `--eval-on`: any file name(s) under `configs/data/` (comma-separated for multiple eval sets)
- `--force`: retrain even if a checkpoint already exists for this exact combination
- `--epochs N`: override `n_epochs` for a quick smoke test (ignored for classical models)

### Full primary grid

Reproduces every (model, channels, eval set) combination used in the report's main figures:

```bash
bash scripts/run_all_experiments.sh
```

### TinySleepNet and Mamba

These two models have a different `forward()` contract (stateful sequence batching for TinySleepNet; whole-night-at-once for Mamba) and are **not** dispatched through `run_experiment.py` — use their dedicated scripts instead:

```bash
python scripts/12_train_tinysleepnet.py --channels eeg_only,eog_only,eeg_eog
python scripts/13_train_mamba_sleep.py --channels eeg_only,eog_only,eeg_eog   # from WSL2, see Environment Setup
```

### Supplementary analyses

Each of these is independently reproducible once the primary grid (and, for DCSM, the DCSM subset) is in place:

```bash
python scripts/07_placebo_temazepam_paired_test.py   # Paired stats test, ST-placebo vs ST-temazepam
python scripts/08_wake_trim_sensitivity.py            # Wake-trim buffer sensitivity (15/30/60 min)
python scripts/09_sc_plus_st_experiment.py            # Combined SC+ST training
python scripts/11_evaluate_on_dcsm.py                 # Zero-shot generalization on DCSM
python scripts/14_multi_seed_grid.py                  # Repeats the full grid over 4 additional seeds
python scripts/15_multi_seed_summary.py               # Aggregates into mean +/- std per combination
```

`scripts/14_multi_seed_grid.py` is long-running (84 model/channel/seed combinations) and writes results incrementally — it can be interrupted and relaunched (with the same command) without losing progress or retraining already-completed combinations.

### Regenerating report figures/tables

```bash
python scripts/04_generate_report_figures.py
```

Reads every CSV under `results/` and regenerates all figures/tables (French and English) into `results/figures/{fr,en}/`.

### Where results land

- `results/comparison_table.csv` — one row per (model, channels, train-on, eval-on); the source of truth for the primary grid. Tracked in git.
- `results/{sc_plus_st_experiment,dcsm_generalization,wake_trim_sensitivity,multi_seed_grid,multi_seed_summary}.csv` — one file per supplementary analysis, same convention. Tracked in git.
- `results/runs*/` — model checkpoints and per-run config/metrics snapshots. **Gitignored** (large, reproducible from the commands above).
- `results/figures/{fr,en}/` — figures and markdown tables. Tracked in git.

---

## Citation

If you build on this work, please cite:

```bibtex
@techreport{saal2026remdetection,
  author      = {Saal, Rudy and Barbonet, Louis and Daneault, Mathieu-Jacques},
  title       = {{REM Sleep Detection: Channel Comparison and Cross-Population Generalization on Sleep-EDF Expanded}},
  institution = {Universit{\'e} Laval},
  year        = {2026},
  note        = {IFT-7030 course project}
}
```

## License

The original code and documentation in this repository are released under the [MIT License](LICENSE). This covers code the three of us wrote; it does not cover the upstream projects we depend on or adapted architectural ideas from (AttnSleep, TinySleepNet, Mamba), which remain under their own licenses — see the note at the bottom of the [LICENSE](LICENSE) file.
