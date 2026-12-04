# Public Transport Delay Prediction

An end-to-end data engineering and machine-learning portfolio project. It takes a public Kaggle dataset from raw CSV through validation, feature engineering, chronological model evaluation, and saved reports.

> **Dataset note:** The source author describes this dataset as simulated. Results demonstrate a reproducible workflow and should not be interpreted as evidence about real transit systems.

## Workflow

```mermaid
flowchart LR
    A[Kaggle CSV] --> B[Schema and data-quality checks]
    B --> C[Feature engineering]
    C --> D[Chronological train/test split]
    D --> E[Preprocessing and logistic regression]
    E --> F[Metrics, predictions, and model artifacts]
```

1. **Extract** the CSV from Kaggle and place it in `data/raw/`.
2. **Validate** required columns, IDs, target values, numeric fields, and timestamps.
3. **Transform** trip date/time and scheduled times into model features.
4. **Train and evaluate** a classifier using earlier dates for training and later dates for testing.
5. **Load/save** the engineered table, fitted model, metrics, confusion matrix, and test predictions locally.

The realized departure and arrival delay columns are deliberately removed before modeling: they would reveal outcomes unavailable at prediction time. The pipeline uses a chronological split rather than a random split to make the evaluation more representative of predicting future trips.

## Dataset

Download **[Public Transport Delays with Weather & Events](https://www.kaggle.com/datasets/khushikyad001/public-transport-delays-with-weather-and-events)** from Kaggle. Extract `public_transport_delays.csv` into `data/raw/` so that the path is:

```text
data/raw/public_transport_delays.csv
```

The Kaggle page lists the dataset license as MIT. Review the [dataset page](https://www.kaggle.com/datasets/khushikyad001/public-transport-delays-with-weather-and-events) for its current terms and attribution. Raw and generated data, model files, and reports are excluded from Git by `.gitignore`.

## Run locally

Requires Python 3.10 or later.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
python -m transport_delays.pipeline
```

If the CSV is elsewhere, pass its path:

```powershell
python -m transport_delays.pipeline --input "C:\path\to\public_transport_delays.csv"
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
python -m transport_delays.pipeline
```

## Outputs

Running the pipeline creates:

| Path | Contents |
| --- | --- |
| `data/processed/engineered_trips.csv` | Validated features and target, without realized delay measurements |
| `models/delay_classifier.joblib` | Fitted preprocessing and logistic-regression pipeline |
| `reports/metrics.json` | Dataset/split counts and classification metrics |
| `reports/confusion_matrix.csv` | Confusion matrix on the later-date test set |
| `reports/test_predictions.csv` | Test trip IDs, labels, and predicted delay probabilities |

## Baseline evaluation

On Kaggle dataset version 1 (2,000 rows), the chronological holdout contained 388 trips. The baseline logistic-regression pipeline achieved **0.544 accuracy**, **0.509 balanced accuracy**, and **0.511 ROC AUC**. The near-chance ROC AUC is a useful limitation to surface: this is a reproducible pipeline demonstration on simulated data, not a validated operational forecasting model.

## Repository structure

```text
.
├── .github/workflows/tests.yml
├── data/raw/                 # Place the Kaggle CSV here; ignored by Git
├── src/transport_delays/
│   ├── data.py               # Validation and feature engineering
│   ├── model.py              # Time split, preprocessing, and evaluation
│   └── pipeline.py           # CLI orchestration and artifact writing
├── tests/
├── .gitignore
├── pyproject.toml
└── README.md
```

## Scope and next steps

This project intentionally keeps the workflow small and inspectable. Useful extensions include comparing a tree-based model against the baseline, adding data-drift checks, and building a scheduled ingestion step. Any performance claims should be based on the generated chronological test report and clearly labeled as results on simulated data.
