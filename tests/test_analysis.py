"""Tests for NYCTaxiAnalyzer."""

from __future__ import annotations

import pytest
from pyspark.sql import SparkSession

from spark_taxi.analysis import NYCTaxiAnalyzer
from spark_taxi.config import DataConfig


def test_complete_analysis_generates_expected_csvs(
    spark: SparkSession, tmp_data_config: DataConfig
) -> None:
    analyzer = NYCTaxiAnalyzer(spark=spark, data_config=tmp_data_config)
    summary = analyzer.run_complete_analysis(sample_size=200)

    assert summary["total_trips"] == 200
    assert summary["avg_distance"] > 0
    assert summary["avg_fare"] > 0
    assert summary["avg_speed_mph"] > 0

    expected_files = [
        "trip_summary.csv",
        "hourly_trips.csv",
        "daily_trips.csv",
        "correlation_matrix.csv",
        "distance_duration_analysis.csv",
        "popular_pickups.csv",
        "popular_dropoffs.csv",
        "popular_routes.csv",
    ]
    for filename in expected_files:
        path = tmp_data_config.results_dir / filename
        assert path.exists(), f"Missing output file {filename}"
        assert path.stat().st_size > 0


def test_correlation_matrix_properties(
    spark: SparkSession, tmp_data_config: DataConfig
) -> None:
    analyzer = NYCTaxiAnalyzer(spark=spark, data_config=tmp_data_config)
    analyzer.load_data(sample_size=250)
    _, corr = analyzer.analyze_distance_duration_relationship()

    for col in ("trip_distance", "trip_duration", "fare_amount"):
        assert corr.loc[col, col] == pytest.approx(1.0)
    assert corr.loc["trip_distance", "fare_amount"] == pytest.approx(
        corr.loc["fare_amount", "trip_distance"]
    )
    assert corr.loc["trip_distance", "fare_amount"] > 0.7


def test_analysis_requires_loaded_data(
    spark: SparkSession, tmp_data_config: DataConfig
) -> None:
    analyzer = NYCTaxiAnalyzer(spark=spark, data_config=tmp_data_config)
    with pytest.raises(RuntimeError, match="No data loaded"):
        analyzer.analyze_temporal_patterns()
