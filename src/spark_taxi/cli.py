"""Command-line interface for NYC Taxi Spark analysis and ML pipelines."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from spark_taxi.analysis import NYCTaxiAnalyzer
from spark_taxi.config import DataConfig
from spark_taxi.predictor import TripDurationPredictor
from spark_taxi.visualization import TaxiDataVisualizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spark-taxi",
        description="NYC Taxi Data Analysis and Trip Duration Prediction with Apache Spark",
    )
    parser.add_argument(
        "command",
        choices=["analyze", "train", "visualize", "all"],
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional path to input CSV or Parquet dataset (uses synthetic data if absent).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory where CSV outputs and charts will be written.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=1000,
        help="Number of synthetic trips to generate when input file is absent.",
    )
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Skip cross-validation hyperparameter tuning during training.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    data_config = DataConfig(results_dir=args.results_dir)

    if args.command in ("analyze", "all"):
        with NYCTaxiAnalyzer(data_config=data_config) as analyzer:
            summary = analyzer.run_complete_analysis(
                file_path=args.input,
                sample_size=args.sample_size,
            )
            logging.info("Analysis complete: %d trips processed.", summary["total_trips"])

    if args.command in ("train", "all"):
        with TripDurationPredictor(data_config=data_config) as predictor:
            predictor.run_complete_ml_pipeline(
                file_path=args.input,
                sample_size=args.sample_size,
                run_tuning=not args.skip_tuning,
            )
            logging.info(
                "ML pipeline complete. Best model: %s (RMSE=%.2fs)",
                predictor.best_model_name,
                predictor.best_rmse or 0.0,
            )

    if args.command in ("visualize", "all"):
        visualizer = TaxiDataVisualizer(results_dir=args.results_dir)
        charts = visualizer.generate_all_visualizations()
        logging.info("Generated %d charts in %s.", len(charts), args.results_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
