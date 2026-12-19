"""Tests for data-driven TaxiDataVisualizer."""

from __future__ import annotations

from pathlib import Path

import pytest
from pyspark.sql import SparkSession

from spark_taxi.analysis import NYCTaxiAnalyzer
from spark_taxi.config import DataConfig
from spark_taxi.predictor import TripDurationPredictor
from spark_taxi.visualization import TaxiDataVisualizer


def test_visualizer_generates_charts_from_real_csvs(
    spark: SparkSession, tmp_data_config: DataConfig
) -> None:
    analyzer = NYCTaxiAnalyzer(spark=spark, data_config=tmp_data_config)
    analyzer.run_complete_analysis(sample_size=200)

    predictor = TripDurationPredictor(spark=spark, data_config=tmp_data_config)
    predictor.run_complete_ml_pipeline(
        sample_size=200,
        run_tuning=False,
        save_artifact=False,
    )

    visualizer = TaxiDataVisualizer(results_dir=tmp_data_config.results_dir)
    charts = visualizer.generate_all_visualizations()

    assert len(charts) == 5
    for chart_path in charts:
        assert chart_path.exists()
        assert chart_path.stat().st_size > 1000


def test_visualizer_raises_when_outputs_missing(tmp_path: Path) -> None:
    visualizer = TaxiDataVisualizer(results_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        visualizer.create_temporal_analysis()
