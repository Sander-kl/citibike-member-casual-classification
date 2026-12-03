# Same Bike, Different Riders? Classifying Citi Bike Members and Casual Riders with Machine Learning

Code for the master thesis of Sander Kloet (Data Science & Society, Tilburg
University). The pipeline predicts whether a Citi Bike trip was made by a
member or a casual rider, using only trip-level, temporal, spatial and
contextual data. Training data is 2024; the held-out test set is
2025-01-01 up to 2025-08-26 (exclusive).

## Repository structure

```
data_preparation/   01-09: download, sampling, EDA/cleaning, external data, merge, downcast
modeling/           config + shared modules + runnable experiment scripts
jobs/               SLURM job scripts for GPU4EDU (with CarbonTracker)
requirements.txt    package versions
```

Data and results are not in the repository (see `.gitignore`). The scripts
create these folders in the repo root: `Raw_data/`, `External_data/`,
`Combined_data/`, `Figures/` (EDA figures) and `outputs/` (modelling tables,
figures and models).

## Setup

```
conda create -n citibike-thesis python=3.11
conda activate citibike-thesis
pip install -r requirements.txt
```

Steps 05 and 06 need API keys in a `.env` file in the repo root (not committed):

```
CENSUS_API_KEY=...       # https://api.census.gov/data/key_signup.html
NYC_OPENDATA_TOKEN=...   # app token for data.ny.gov / NYC Open Data
```

Two files must be downloaded by hand from NOAA Climate Data Online
(Local Climatological Data, NYC Central Park, WBAN:94728, metric units):
`External_data/NOAA.csv` (2024) and `External_data/NOAA_2025.csv` (2025).

## Data sources

| Source | Used for | Access |
|---|---|---|
| Citi Bike trip data | trips, target (`member_casual`) | https://s3.amazonaws.com/tripdata/ (step 01) |
| NOAA Local Climatological Data | hourly weather | https://www.ncei.noaa.gov/cdo-web/ (manual) |
| ACS 5-year estimates 2024 (B19013, B01003) | income, population per tract | Census API (step 05) |
| NYC 2020 census tracts | station-to-tract join, borough | NYC Open Data, dataset 63ge-mke6 (step 05) |
| MTA subway stations | distance to subway | data.ny.gov, dataset 5f5g-n3cz (step 06) |

## How to run

All scripts are run from the repo root. The `# %%` cells also work in an
interactive window (VS Code).

### 1. Data preparation (local)

Run the steps in order. Each header lists its inputs and outputs.

| Step | Script | Output |
|---|---|---|
| 01 | `01_download_citi_bike.py` | `Raw_data/*.csv` |
| 02 | `02_build_train_sample.py` | 15% per month of 2024 |
| 03 | `03_eda_and_cleaning.py` | cleaning rules, trip features, EDA figures |
| 04 | `04_load_weather.py` | hourly weather 2024 |
| 05 | `05_load_acs.py` | ACS income/population and borough per station |
| 06 | `06_load_subway.py` | distance to subway, out-of-scope stations |
| 07 | `07_merge_train_features.py` | `train_2024_full_features.parquet` |
| 08 | `08_build_test_set.py` | `test_2025_full_features.parquet` (1% per month, rules fixed on 2024) |
| 09 | `09_downcast_dtypes.py` | `*_downcast.parquet`, the input of all modelling |

```
python data_preparation/01_download_citi_bike.py
...
python data_preparation/09_downcast_dtypes.py
```

### 2. Modelling

Shared modules (imported, not run):

- `config.py`: paths, seed (42), test period, fold settings, feature groups
- `prepare_data.py`: loading, deterministic recoding, `build_xy`, missingness indicators
  (run as a script for sanity checks)
- `folds.py`: expanding-window folds over 2024 (train Jan to month k, validate month k+1;
  9 folds, Apr-Dec), with the last 14 days of each training window as inner slice
- `models.py`: the seven models behind one interface; per-fold preprocessing
  (imputation, one-hot, scaling) fitted on training rows only
- `evaluate.py`: threshold choice on the inner slice (max casual-class F1) and metrics

Run order (the GPU steps were run on GPU4EDU, see `jobs/`):

| Order | Script | What | Job script |
|---|---|---|---|
| 1 | `check_folds.py` | check and tabulate the folds | |
| 2 | `tune.py <i>` / `tune.py summary` | grid search (45 combinations, 10% sample, full feature set) -> `best_params.json` | `tune_array.sh` |
| 3 | `run_cv.py` | all models x 4 cumulative feature sets x 9 folds | `test_cv.sh` (2%), `full_cv.sh` |
| 4 | `compare_models.py` | paired Wilcoxon tests with Holm correction (RQ1, RQ2) | |
| 5 | `final_test.py` | train on all of 2024, score once on the 2025 test period | `final_test.sh` |
| 6 | `error_analysis.py` | errors by segment, class overlap (CV predictions) | |
| 7 | `interpretability.py` | permutation importance, XGBoost SHAP (RQ3) | |

On GPU4EDU, from the repo root:

```
sbatch jobs/tune_array.sh          # then: python modeling/tune.py summary
sbatch jobs/full_cv.sh
sbatch jobs/final_test.sh
```

`run_cv.py`, `tune.py` and `final_test.py` save each result immediately and skip
finished runs, so a job that hits the time limit can simply be resubmitted.

## Reproducibility

- Fixed seed 42 for sampling, models and the neural network (`config.SEED`).
- All choices (cleaning rules, station lookups, thresholds, hyperparameters)
  are made on 2024 data only; the 2025 test set is used once in `final_test.py`.
- GPU runs: GPU4EDU, NVIDIA A40. Energy and emissions were measured with
  CarbonTracker (logs in `jobs/carbon_*`).
- GPU results (XGBoost, PyTorch) can differ slightly between hardware and
  library versions.
