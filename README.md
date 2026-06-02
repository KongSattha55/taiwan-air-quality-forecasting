# Taiwan PM2.5 Forecasting

This repository contains a Version 4 Taiwan PM2.5 forecasting pipeline using hourly Taiwan EPA air-quality data from 2016-2024, merged Central Weather Administration (CWA) hourly weather, leakage-safe feature engineering, and PyTorch sequence models.

The current production target is next-hour PM2.5 (`t+1`) in ug/m3. Model inputs use 24-hour sequences over 202 engineered features. The best completed full-run model is CNN-GRU with test MAE 2.4902 ug/m3 and R2 0.8804.

Metrics and status in this README are taken from `doc.md` as of 2026-06-02.

## Project Overview

- **Goal:** forecast next-hour PM2.5 for Taiwan EPA stations using pollutant, weather, temporal, spatial, lag, and rolling-window signals.
- **Scope:** Version 4 modeling over 5,528,062 cleaned hourly records from 101 EPA stations.
- **Target:** `PM2.5` at `t+1`, evaluated after denormalization to ug/m3.
- **Modeling framework:** PyTorch, with MPS/CUDA/CPU device selection.
- **Best completed model:** CNN-GRU hybrid, 24-hour sequence length.
- **Primary documentation:** `doc.md` contains the detailed project history, notebook audit notes, and experiment logs.

## Dataset

| Item | Value |
|---|---|
| Air-quality source | Taiwan Air Quality Index Data 2016-2024 (`Dataset/taiwan-air-quality-data-20162024.csv`) |
| Weather source | CWA hourly weather from Raingel/historical_weather |
| Cleaned rows | 5,528,062 |
| Date range | 2016-11-25 to 2024-08-31 |
| Stations retained | 101 EPA stations |
| Counties | 22 |
| Cleaned columns | 28 |
| Engineered columns | 206 |
| Model input features | 202 |
| Target | Next-hour PM2.5 |
| Primary model file | `Dataset/taiwan_aq_features.parquet` |

Cleaning and preparation highlights:

- Duplicate rows removed: 128,511 exact duplicates plus 220,896 duplicate `(sitename, DateTime)` keys.
- MAD outlier removal: 371,062 pollutant outliers removed before interpolation.
- Missing values recovered by interpolation: 1,334,026.
- Coordinate imputation: longitude/latitude NaN reduced from 932,835 rows to 5,986 rows.
- Final weather fill rates: Temperature 100.00%, RelativeHumidity 99.97%, WindSpeed 100.00%, WindDirection 100.00%.
- Feature engineering output: 5,528,062 rows x 206 columns, with 178 created features and 0 skipped requested features.

Chronological split:

| Split | Rows | Period |
|---|---:|---|
| Train | 3,869,642 | 2016-11-25 to 2022-06-07 |
| Validation | 829,196 | 2022-06-07 to 2023-07-19 |
| Test | 829,224 | 2023-07-19 to 2024-08-31 |

Prepared sequence counts:

| Sequence length | Train | Validation | Test |
|---|---:|---:|---:|
| 24h | 3,867,338 | 829,148 | 829,152 |
| 48h | 3,865,034 | 829,100 | 829,080 |
| 72h | 3,862,730 | 829,052 | 829,008 |

## Pipeline Diagram

```mermaid
flowchart TD
    A[Raw Taiwan AQI CSV<br/>2016-2024] --> B[data_cleaning.ipynb]
    W[CWA hourly weather<br/>Raingel historical_weather] --> C[cwa_weather_download.ipynb]
    C --> D[cwa_weather_merge.ipynb]
    D --> E[cwa_weather_improve.ipynb]
    B --> E
    E --> F[Dataset/taiwan_aq_cleaned.csv<br/>5.53M rows x 28 cols]
    F --> G[eda_key_features.ipynb]
    F --> H[feature_selection.ipynb]
    F --> I[feature_engineering.ipynb]
    I --> J[Dataset/taiwan_aq_features.parquet<br/>206 columns]
    J --> K[01_prepare_sequences.ipynb]
    K --> L[scaled_data.dat + split index arrays]
    L --> M[ANN / RNN / GRU baselines]
    L --> N[CNN-GRU hybrid]
    L --> O[CNN-Transformer short validation]
    M --> P[results/model_comparison.csv]
    N --> P
    O --> Q[results/cnn_transformer_validation_metrics.csv]
```

## Results

Test metrics are reported on denormalized PM2.5 in ug/m3. The baseline comparison uses 24-hour sequences.

| Rank | Model | Run scope | MAE | RMSE | R2 | MAPE % | SMAPE % | USG accuracy | Params |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **CNN-GRU** | Full test set | **2.4902** | **3.4809** | **0.8804** | **24.91** | **25.70** | **70.1%** | 336,001 |
| 2 | RNN | Full test set | 2.5359 | 3.5279 | 0.8771 | 25.81 | 26.02 | 62.5% | 85,889 |
| 3 | GRU | Full test set | 2.5743 | 3.5401 | 0.8763 | 27.44 | 26.21 | 64.5% | 236,929 |
| 4 | ANN | Full test set | 2.8685 | 3.9740 | 0.8441 | 33.89 | 28.38 | 40.3% | 2,659,073 |
| - | CNN-Transformer | Short validation, 500K train seqs | 2.6530 | 3.6384 | 0.8825 | - | - | 68.4% | - |
| - | LSTM | Deferred | - | - | - | - | - | - | - |

Key result: CNN-GRU is the best completed full-run model by MAE, RMSE, R2, and USG accuracy. The CNN-Transformer short validation slightly exceeded CNN-GRU on R2, but it used a short validation scope and is not yet a completed full-run replacement.

## Repository Structure

```text
.
|-- doc.md                              # Detailed project documentation and metrics source
|-- data_cleaning.ipynb                 # Clean raw AQ data, bounds checks, MAD filtering, interpolation
|-- eda_key_features.ipynb              # EDA, station/county summaries, lag/correlation outputs
|-- feature_selection.ipynb             # Correlation, MI, RF, and LightGBM feature ranking
|-- feature_engineering.ipynb           # Leakage-safe lag, rolling, weather, interaction, spatial features
|-- cwa_weather_download.ipynb          # Download and consolidate CWA hourly weather
|-- cwa_weather_merge.ipynb             # Merge CWA weather into cleaned AQ rows
|-- cwa_weather_improve.ipynb           # k=5 cascade and residual weather imputation
|-- 01_prepare_sequences.ipynb          # Build scalers, memmap, and split sequence index arrays
|-- 02_train_ann_baseline.ipynb         # ANN baseline
|-- 03_train_rnn_baseline.ipynb         # RNN baseline
|-- 04_train_gru_baseline.ipynb         # GRU baseline
|-- 05_train_lstm_baseline.ipynb        # LSTM baseline, currently deferred
|-- 06_compare_baseline_models.ipynb    # Baseline comparison plots and tables
|-- 06_train_cnn_gru_hybrid.ipynb       # CNN-GRU notebook
|-- 07_train_cnn_transformer.ipynb      # CNN-Transformer notebook
|-- 08_eval_cnn_transformer.ipynb       # CNN-Transformer evaluation notebook
|-- 09_compare_hybrid_models.ipynb      # Hybrid model comparison notebook
|-- train_cnn_gru.py                    # Standalone CNN-GRU training/evaluation
|-- eval_cnn_gru.py                     # Standalone CNN-GRU checkpoint evaluation
|-- train_cnn_transformer.py            # Standalone CNN-Transformer short validation
|-- pytorch_utils.py                    # Shared Dataset, loaders, training, metrics, plotting helpers
|-- Dataset/
|   |-- taiwan_aq_cleaned.csv           # Cleaned AQ + weather data
|   |-- taiwan_aq_features.csv          # Full engineered CSV
|   |-- taiwan_aq_features.parquet      # Primary model input
|   |-- cwa_weather_historical.csv      # Consolidated CWA weather
|   |-- epa_cwa_station_mapping.csv     # EPA to CWA nearest-station mapping
|   `-- sequences/                      # scaled_data.dat, meta.json, split index arrays
|-- models/
|   |-- checkpoints/                    # Saved model checkpoints
|   `-- scalers/                        # RobustScaler and StandardScaler artifacts
`-- results/                            # Metrics, reports, comparison CSVs, plots
```

## Reproducibility Instructions

1. Create an environment with Python 3.11+ and install the project dependencies used by the notebooks and scripts:

   ```bash
   pip install numpy pandas pyarrow scikit-learn scipy matplotlib seaborn torch lightgbm jupyter
   ```

2. Prepare the cleaned dataset and weather-enriched features:

   ```bash
   jupyter nbconvert --to notebook --execute data_cleaning.ipynb --inplace
   jupyter nbconvert --to notebook --execute cwa_weather_download.ipynb --inplace
   jupyter nbconvert --to notebook --execute cwa_weather_merge.ipynb --inplace
   jupyter nbconvert --to notebook --execute cwa_weather_improve.ipynb --inplace
   jupyter nbconvert --to notebook --execute feature_engineering.ipynb --inplace
   ```

3. Prepare model sequences and scalers:

   ```bash
   jupyter nbconvert --to notebook --execute 01_prepare_sequences.ipynb --inplace
   ```

4. Reproduce completed baseline and CNN-GRU results:

   ```bash
   jupyter nbconvert --to notebook --execute 02_train_ann_baseline.ipynb --inplace
   jupyter nbconvert --to notebook --execute 03_train_rnn_baseline.ipynb --inplace
   jupyter nbconvert --to notebook --execute 04_train_gru_baseline.ipynb --inplace
   python train_cnn_gru.py
   ```

5. Evaluate the saved CNN-GRU checkpoint without retraining:

   ```bash
   python eval_cnn_gru.py
   ```

6. Run the CNN-Transformer short validation experiment:

   ```bash
   python train_cnn_transformer.py
   ```

7. Compare outputs in:

   ```text
   results/model_comparison.csv
   results/model_metrics.csv
   results/cnn_gru_metrics.csv
   results/cnn_transformer_validation_metrics.csv
   results/plots/modeling/
   ```

Notes:

- The pipeline is intentionally chronological: train, validation, and test splits are not shuffled.
- Scalers are fitted only on sampled training rows, then applied to validation and test.
- Sequence data is stored in `Dataset/sequences/scaled_data.dat`; ensure sufficient disk space before regenerating it.
- `Dataset/taiwan_aq_features.csv` is large. Prefer `Dataset/taiwan_aq_features.parquet` for model loading.
- As of `doc.md` 2026-06-02, `feature_engineering.ipynb` should be re-run after the latest coordinate fix if exact feature parity with the latest cleaned CSV is required.
