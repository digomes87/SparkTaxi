# SparkTaxi: NYC Taxi Analytics & Trip Duration Prediction

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark-4.2%2B-E25A1C?logo=apachespark&logoColor=white)
![Java](https://img.shields.io/badge/Java-17%20%7C%2021%20%7C%2025-ED8B00?logo=openjdk&logoColor=white)
![uv](https://img.shields.io/badge/uv-managed-DE5FE9?logo=uv&logoColor=white)
![Ruff](https://img.shields.io/badge/lint-ruff-261230?logo=ruff&logoColor=white)
![Mypy](https://img.shields.io/badge/types-mypy-2A6DB2)

End-to-end data analysis, machine learning, and visualization pipeline for NYC taxi trips built on **Apache Spark (PySpark 4.x)** and **Spark MLlib**.

It processes CSV or Parquet datasets (such as the Kaggle NYC Taxi Trip Duration dataset) and includes a deterministic synthetic generator (`seed=42`) so the entire pipeline runs out of the box without manual data setup.

## Pipeline Architecture

```mermaid
flowchart LR
    Input["CSV / Parquet or<br/>Synthetic Generator"] --> Analysis["NYCTaxiAnalyzer<br/>(Spark SQL & stat.corr)"]
    Input --> ML["TripDurationPredictor<br/>(Spark MLlib Pipeline)"]
    Analysis --> CSV["results/*.csv"]
    ML --> CSV
    ML --> Model["artifacts/trip_duration_model"]
    CSV --> Viz["TaxiDataVisualizer<br/>(Matplotlib & Seaborn)"]
    Viz --> Charts["results/*.png"]
```

## Key Highlights

- **Scalable Spark SQL Analytics**: Explicit schema (`TAXI_SCHEMA`), Adaptive Query Execution (AQE), Apache Arrow enabled, and Pearson correlations computed natively in Spark (`df.stat.corr`) without collecting raw datasets to the driver.
- **Accurate Geospatial Features**: Great-circle **Haversine** distance implemented both as a Spark SQL expression (`spark_taxi.geo.haversine_miles`) and a Python scalar helper.
- **Leakage-Free MLlib Pipeline**: Deterministic 80/20 train/test split, temporal & rush-hour feature engineering, side-by-side comparison of **Linear Regression**, **Random Forest**, and **Gradient Boosted Trees**, optional `CrossValidator` tuning, feature importance export, and `PipelineModel` persistence.
- **Data-Driven Visualizations**: Every chart is generated directly from `results/*.csv` produced by the Spark jobs, with zero hardcoded numbers.
- **Modern Python Tooling**: Managed with `mise` and `uv`, typed with `mypy`, linted with `ruff`, and verified with a `pytest` suite.

## Requirements

- **Python** 3.12+ (configured in `mise.toml` and `.python-version`)
- **Java** 17, 21, or 25 LTS (required by Apache Spark 4.x)
- **[uv](https://docs.astral.sh/uv/)** for dependency and virtualenv management

## Quick Start

```bash
git clone https://github.com/digomes87/SparkTaxi.git
cd SparkTaxi
mise install
uv sync
```

Run the full end-to-end pipeline (exploratory analysis + ML training + chart generation):

```bash
uv run spark-taxi all
```

### Using Real NYC Taxi Data

Download the dataset from Kaggle ([NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration/data)) and either place it at `data/raw/nyc_taxi_data.csv` or pass `--input`:

```bash
uv run spark-taxi all --input /path/to/nyc_taxi_data.parquet
```

Both `.csv` and `.parquet` inputs are supported.

## CLI Reference

```bash
uv run spark-taxi <command> [options]
```

| Command | Description |
| :--- | :--- |
| `analyze` | Runs temporal, distance/duration/fare, correlation, and popular route analyses (`results/*.csv`). |
| `train` | Trains Linear Regression, Random Forest, and GBT models, exports metrics/importances, and saves the best `PipelineModel` to `artifacts/`. |
| `visualize` | Reads `results/*.csv` and renders all PNG charts into `--results-dir`. |
| `all` | Executes `analyze`, `train`, and `visualize` sequentially. |

| Option | Default | Description |
| :--- | :--- | :--- |
| `--input PATH` | `data/raw/nyc_taxi_data.csv` | Input CSV or Parquet dataset (falls back to synthetic data if missing). |
| `--results-dir PATH` | `results` | Output directory for CSV summaries and PNG charts. |
| `--sample-size INT` | `1000` | Number of synthetic trips generated when no input file exists. |
| `--skip-tuning` | `false` | Skips `CrossValidator` hyperparameter tuning for faster runs. |

### Programmatic API

```python
from spark_taxi import NYCTaxiAnalyzer, TaxiDataVisualizer, TripDurationPredictor

with NYCTaxiAnalyzer() as analyzer:
    summary = analyzer.run_complete_analysis(sample_size=1000)

with TripDurationPredictor() as predictor:
    metrics = predictor.run_complete_ml_pipeline(sample_size=1000, run_tuning=True)

visualizer = TaxiDataVisualizer(results_dir="results")
visualizer.generate_all_visualizations()
```

## Configuration

Override Spark runtime settings via environment variables:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `SPARK_MASTER` | `local[*]` | Spark master URL. |
| `SPARK_DRIVER_MEMORY` | `4g` | JVM heap memory allocated to the driver. |
| `SPARK_EXECUTOR_MEMORY` | `4g` | JVM heap memory allocated to executors. |
| `SPARK_DRIVER_HOST` | `127.0.0.1` | Host address bound by the Spark driver. |
| `PYSPARK_PYTHON` | `sys.executable` | Python binary used by Spark workers (defaults to active venv). |

## Reference Results

Output from `uv run spark-taxi all --sample-size 1000 --skip-tuning` (`seed=42`):

### Trip KPIs

| Metric | Mean | Std Dev | Min | Max |
| :--- | ---: | ---: | ---: | ---: |
| Distance (miles) | 4.59 | 3.02 | 0.35 | 13.31 |
| Duration (seconds) | 1,446.15 | 972.61 | 150.00 | 6,000.00 |
| Fare ($) | $26.33 | $14.24 | $5.54 | $73.40 |
| Speed (mph) | 11.42 | 3.56 | 3.13 | 19.34 |
| Fare per Mile | $5.74 | — | — | — |

### Pearson Correlation Matrix

| | Distance | Duration | Fare |
| :--- | ---: | ---: | ---: |
| **Distance** | 1.000 | 0.855 | 0.988 |
| **Duration** | 0.855 | 1.000 | 0.921 |
| **Fare** | 0.988 | 0.921 | 1.000 |

### Model Comparison (Hold-out Test Split)

| Model | RMSE (s) | MAE (s) | R² |
| :--- | ---: | ---: | ---: |
| **Gradient Boosted Trees** | **419.69** | **298.92** | **0.8053** |
| Random Forest | 449.37 | 306.11 | 0.7768 |
| Linear Regression | 467.60 | 322.05 | 0.7583 |

Top predictive features (GBT): `distance_miles` (46.0%), `pickup_hour` (21.3%), `pickup_latitude` (8.4%), `dropoff_latitude` (5.0%), `is_weekend` (4.9%).

## Visualizations

| Temporal Patterns | Statistical Overview |
| :---: | :---: |
| ![Temporal Analysis](docs/images/temporal_analysis.png) | ![Statistical Overview](docs/images/statistical_overview.png) |

| Correlation Matrix | Model Performance & Feature Importance |
| :---: | :---: |
| ![Correlation Analysis](docs/images/correlation_analysis.png) | ![Model Performance](docs/images/model_performance.png) |

![KPI Dashboard](docs/images/kpi_dashboard.png)

## Development & Testing

```bash
# Run unit and integration tests
uv run pytest -v

# Lint and format check
uv run ruff check src tests

# Static type checking
uv run mypy src tests
```

## Project Structure

```text
SparkTaxi/
├── .devcontainer/
│   └── devcontainer.json       # Codespaces / Dev Container setup (Python 3.12 + Java 21)
├── artifacts/                  # Persisted Spark MLlib PipelineModels (gitignored)
├── data/
│   ├── raw/                    # Raw input datasets (gitignored)
│   └── processed/              # Processed datasets (gitignored)
├── docs/images/                # Reference charts rendered from pipeline outputs
├── results/                    # Generated CSVs and PNG charts (gitignored)
├── src/spark_taxi/
│   ├── __init__.py             # Public package exports
│   ├── analysis.py             # Spark exploratory analysis & KPI aggregation
│   ├── cli.py                  # spark-taxi CLI entrypoint
│   ├── config.py               # SparkConfig, DataConfig, and TAXI_SCHEMA
│   ├── geo.py                  # Haversine distance (Spark SQL & scalar)
│   ├── predictor.py            # Spark MLlib training, tuning, and persistence
│   ├── sample_data.py          # Deterministic synthetic NYC taxi generator
│   └── visualization.py        # Matplotlib/Seaborn charts from results/*.csv
├── tests/
│   ├── conftest.py             # Session-scoped SparkSession fixture
│   ├── test_analysis.py
│   ├── test_geo.py
│   ├── test_predictor.py
│   └── test_visualization.py
├── mise.toml
├── pyproject.toml
└── README.md
```
