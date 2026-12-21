# Predictive Incident Alerting

A lightweight Python time-series alerting pipeline that generates synthetic univariate telemetry, extracts multiscale sliding-window features, trains four classifiers with chronological cross-validation and embargo gaps, and evaluates detection quality and lead time.

The classification target uses a forward horizon (`H = 10`), but at the validation F1-optimal threshold (`0.8185`) the selected model primarily acts as an early-onset detector rather than predicting incidents prior to start (`0/6` alerts before start and `6/6` during incident on the test split for `SEED = 167`, median lead time `-5.5` steps, with `0` `memory_leak` incidents falling into that 15% test tail).

## Quick Start

```bash
pip install -r requirements.txt
python src/prepare_data.py
python src/train.py
python src/evaluate.py
python src/predict.py
pytest tests/ -v
```

Logs are appended to `pipeline.log` with per-script tags (`[prepare_data]`, `[train]`, `[evaluate]`, `[predict]`).

## Problem Formulation

At each time step `t`, predict whether any incident label occurs within the next `H = 10` steps:

- **Target (`y`):** `1` if any `labels[t : t + H] == 1`, else `0`.
- **Feature windows:** Short window (`W = 20`) for rapid shifts and Long window (`W = 100`) for baseline context and slow drift (`12` features total: `Short_Mean`, `Short_p90`, `Short_p99`, `Short_Min`, `Short_Trend`, `Short_Std`, `Short_Kurtosis`, `Long_Mean`, `Long_Std`, `Long_Trend`, `Mean_Ratio`, `Std_Ratio`).
- **Chronological splits with embargo:** 70% train / 15% val / 15% test with an embargo gap of `LONG_WINDOW + HORIZON = 110` samples between splits so no window or label horizon overlaps across split boundaries.

## Synthetic Data (`src/generate_synthetic_timeseries.py`)

Uses a local `numpy.random.default_rng(seed)` (no global RNG state). The base signal combines a diurnal sine wave (period 1440, centered at 50, amplitude 10), Student-t noise (`df = 4`, `scale = 6.0`), and a random-walk drift (`std = 0.15`), with 50 injected incidents across 4 types (`traffic_spike`, `resource_saturation`, `memory_leak`, `cascading_failure`) and 20 unlabeled false precursors.

| Split | Normal (`y=0`) | Incident (`y=1`) | Total |
|-------|---------------:|-----------------:|------:|
| Train (70%) | 7,722 | 2,701 | 10,423 |
| Val (15%) | 1,811 | 312 | 2,123 |
| Test (15%) | 1,741 | 383 | 2,124 |

## Models & Validation Protocol

1. **Rule-Based Baseline** (`src/rule_based.py`): triggers when `Mean_Ratio > 1.15` or `Short_p99 > 75`.
2. **Logistic Regression**: `StandardScaler` + `LogisticRegression(class_weight='balanced')`.
3. **Random Forest**: `GridSearchCV` over `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf` with `class_weight='balanced'`.
4. **Gradient Boosting (Calibrated)**: `GridSearchCV` + `CalibratedClassifierCV(method='isotonic', cv=TimeSeriesSplit(n_splits=3, gap=110))`.

All ML models use 5-fold `TimeSeriesSplit(gap=110)` during training. Operating thresholds (F1-optimal and P >= 0.90) and **best-model selection (by validation PR-AUC)** are determined strictly on the validation set; the test set is used only for final reporting.

### Training Cross-Validation PR-AUC (5-fold `TimeSeriesSplit`, `gap=110`)

| Model | CV PR-AUC |
|-------|----------:|
| Gradient Boosting | 0.7297 |
| Random Forest | 0.7208 |
| Logistic Regression | 0.7045 |
| Rule-Based (train PR-AUC) | 0.5409 |

### Validation Selection & Test Set Results (F1-Optimal Threshold)

| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Precision | Recall | F1 | F1-Thresh | P90-Thresh |
|-------|-----------:|------------:|-------------:|----------:|-------:|---:|----------:|-----------:|
| Rule-Based | 0.5818 | 0.3647 | 0.7473 | 0.3131 | 0.7807 | 0.4469 | 0.6716 | 1.0000 |
| **Logistic Regression** | **0.7722** | **0.7751** | **0.8880** | **0.8850** | **0.6632** | **0.7582** | **0.8185** | **0.8150** |
| Random Forest | 0.7487 | 0.7904 | 0.8966 | 0.7621 | 0.8198 | 0.7899 | 0.5181 | 0.9311 |
| Gradient Boosting | 0.7355 | 0.7811 | 0.8698 | 0.8488 | 0.6449 | 0.7329 | 0.5031 | 0.8638 |

Selected model on validation: **Logistic Regression** (`Val PR-AUC = 0.7722`). Although **Random Forest** achieves slightly higher Test PR-AUC (`0.7904` vs `0.7751`) and Test F1 (`0.7899` vs `0.7582`), we keep the validation winner to avoid model-selection leakage on a small test sample (`n = 6` incidents).

![Model Comparison](results/model_comparison.png)

## Test Evaluation & Lead Time (`Logistic Regression`)

Classification report on test (`TP = 254`, `FP = 33`, `FN = 129`):

| Class | Precision | Recall | F1 | Support |
|-------|----------:|-------:|---:|--------:|
| Normal | 0.93 | 0.98 | 0.95 | 1,741 |
| Incident | 0.89 | 0.66 | 0.76 | 383 |

| Confusion Matrix | Precision-Recall Curve |
| :---: | :---: |
| <img src="results/confusion_matrix.png" height="280"> | <img src="results/pr_curve.png" height="280"> |

![Model Predictions](results/predictions_plot.png)
![Threshold Sensitivity](results/threshold_sensitivity.png)
![Error Analysis](results/error_analysis.png)
![Feature Importances (Random Forest)](results/feature_importances.png)

### Per-Incident Lead Time (Test Set)

First alarm within `[start - HORIZON, end)` (`lead_time = start - first_alarm`; positive means before incident onset):

| Incident Type | Window | First Alarm | Timing |
|---------------|--------|------------:|--------|
| `traffic_spike` | `[13198-13260]` | 13201 | during (+3 after start) |
| `resource_saturation` | `[13287-13372]` | 13292 | during (+5 after start) |
| `traffic_spike` | `[13691-13734]` | 13697 | during (+6 after start) |
| `cascading_failure` | `[14043-14106]` | 14058 | during (+15 after start) |
| `cascading_failure` | `[14231-14267]` | 14241 | during (+10 after start) |
| `resource_saturation` | `[14568-14608]` | 14570 | during (+2 after start) |

Summary: **6/6 detected**, **0 before start**, **6 during incident**, **0 missed**, median lead time **-5.5 steps**.

## Inference Demo (`src/predict.py`)

Loads the validation-selected model (`Logistic Regression`), generates an unseen 3,000-step series with `seed = SEED + 999` (10 incidents, 5 false precursors), applies the validation F1-optimal threshold (`0.818`) and alarm cooldown (`COOLDOWN_STEPS = 25`):

- Raw positive predictions: `438 / 2,890` -> `22` alerts after cooldown
- Incident detection: `9/10` (`90%`: `1` before start, `8` during incident, `1` `memory_leak` missed)

## Known Limitations

- **100% synthetic univariate data:** Telemetry, noise, and incident signatures are generated in Python rather than collected from real cloud infrastructure, and only a single metric channel is modeled.
- **Small test incident sample (`n = 6`):** Only 6 incidents fall in the 15% test split for `SEED = 167` (and `memory_leak` does not occur in this tail slice), so per-type recall and model rankings have high variance.
- **Target `y = 1` includes incident duration:** Because `y = 1` is active both `H = 10` steps before onset and throughout the incident itself, standard binary recall conflates early warnings with in-progress detections. On the test split, all 6 detections fired 2–15 steps after incident start (0 early warnings before onset).
- **Flat `src/` imports:** Modules inside `src/` use flat sibling imports (e.g. `import config`), so scripts must be run directly via `python src/<script>.py` (or with `PYTHONPATH=src`).

## Testing & CI

`pytest tests/ -v` runs 14 unit and smoke tests covering synthetic data generation (determinism and seed variation), sliding-window shapes and labels, embargo-gap leakage checks, cooldown logic (including index `0`), threshold selection, and the rule-based baseline. `.github/workflows/ci.yml` runs `pytest` on Python 3.11 and 3.12 on push and pull request.
