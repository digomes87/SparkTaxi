"""Shared pytest fixtures for SparkTaxi tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from pyspark.sql import SparkSession

from spark_taxi.config import DataConfig, SparkConfig


@pytest.fixture(scope="session")
def spark() -> Iterator[SparkSession]:
    """Provide a lightweight local SparkSession shared across all tests."""
    config = SparkConfig(
        app_name="SparkTaxiTestSuite",
        master="local[2]",
        driver_memory="2g",
        executor_memory="2g",
        shuffle_partitions=2,
    )
    session = config.create_spark_session()
    yield session
    session.stop()


@pytest.fixture
def tmp_data_config(tmp_path: Path) -> DataConfig:
    """Provide an isolated DataConfig rooted inside pytest's tmp_path."""
    config = DataConfig(
        data_dir=tmp_path / "data",
        results_dir=tmp_path / "results",
        artifacts_dir=tmp_path / "artifacts",
    )
    config.create_directories()
    return config
