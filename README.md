# NYC Taxi Data Analysis with Apache Spark

Data analysis, visualization, and trip duration prediction pipeline for NYC taxi trips built with Apache Spark (PySpark 4.x) and Spark MLlib.

## Overview

- **Temporal Pattern Analysis**: Trip volume by hour of day and day of week.
- **Distance, Duration, Speed & Fare Analysis**: Aggregated KPIs and Pearson correlations computed natively in Spark.
- **Popular Routes Analysis**: Top pickup zones, dropoff zones, and origin-destination pairs.
- **Trip Duration Prediction (MLlib)**: Compares Linear Regression, Random Forest, and Gradient Boosted Trees with Haversine distance, rush-hour/weekend features, cross-validation tuning, feature importance extraction, and model persistence.
- **Data-Driven Visualizations**: Generates PNG charts directly from the CSV outputs produced by Spark.

## Requirements

- Python 3.12+ (managed via `mise.toml` and `uv`)
- Java 17, 21, or 25 LTS (required by Apache Spark 4.x)
- [uv](https://docs.astral.sh/uv/) for dependency management

## Setup

```bash
git clone <repository-url>
cd SparkTaxi
mise install
uv sync
```

## Dataset

Designed for the [NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration/data) dataset (CSV or Parquet). Place a file at `data/raw/nyc_taxi_data.csv` or pass `--input <path>` to the CLI.

If no input file is present, the pipeline automatically generates a deterministic synthetic NYC taxi dataset (`seed=42`) so you can run and test everything out of the box.

## Usage

Run the full pipeline (analysis + ML training + charts):

```bash
uv run spark-taxi all
```

Or run individual stages:

```bash
# Exploratory analysis only
uv run spark-taxi analyze

# Train ML models (pass --skip-tuning for a faster run)
uv run spark-taxi train

# Generate PNG charts from results/*.csv
uv run spark-taxi visualize

# Use a custom dataset and output directory
uv run spark-taxi all --input data/raw/nyc_taxi_data.csv --results-dir results
```

### Programmatic API

```python
from spark_taxi import NYCTaxiAnalyzer, TaxiDataVisualizer, TripDurationPredictor

with NYCTaxiAnalyzer() as analyzer:
    summary = analyzer.run_complete_analysis()

with TripDurationPredictor() as predictor:
    results = predictor.run_complete_ml_pipeline()

visualizer = TaxiDataVisualizer(results_dir="results")
visualizer.generate_all_visualizations()
```

## Configuration

Spark session settings can be overridden via environment variables:

- `SPARK_MASTER` (default: `local[*]`)
- `SPARK_DRIVER_MEMORY` (default: `4g`)
- `SPARK_EXECUTOR_MEMORY` (default: `4g`)

## Testing & Quality Checks

```bash
uv run pytest
uv run ruff check src tests
uv run mypy src tests
```

## Project Structure

```
SparkTaxi/
├── .devcontainer/
│   └── devcontainer.json
├── artifacts/                  # Persisted Spark MLlib PipelineModels
├── data/
│   ├── raw/                    # Raw input datasets (gitignored)
│   └── processed/              # Processed datasets (gitignored)
├── docs/images/                # Sample rendered charts
├── results/                    # Generated CSVs and PNG charts (gitignored)
├── src/spark_taxi/
│   ├── __init__.py
│   ├── analysis.py             # Spark exploratory analysis & KPI aggregation
│   ├── cli.py                  # spark-taxi CLI entrypoint
│   ├── config.py               # SparkSession, DataConfig, and TAXI_SCHEMA
│   ├── geo.py                  # Haversine distance (Spark SQL & scalar)
│   ├── predictor.py            # Spark MLlib training, tuning, and persistence
│   ├── sample_data.py          # Deterministic synthetic NYC taxi generator
│   └── visualization.py        # Matplotlib/Seaborn charts from results/*.csv
├── tests/
│   ├── conftest.py
│   ├── test_analysis.py
│   ├── test_geo.py
│   ├── test_predictor.py
│   └── test_visualization.py
├── mise.toml
├── pyproject.toml
└── README.md
```

## Sample Visualizations

![Temporal Analysis](docs/images/temporal_analysis.png)
![Statistical Overview](docs/images/statistical_overview.png)
![Correlation Analysis](docs/images/correlation_analysis.png)
![KPI Dashboard](docs/images/kpi_dashboard.png)
![Model Performance](docs/images/model_performance.png)
