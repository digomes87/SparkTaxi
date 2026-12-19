"""Configuration settings for Spark sessions, data paths, and schemas."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import types as T

TAXI_SCHEMA = T.StructType(
    [
        T.StructField("id", T.StringType(), True),
        T.StructField("vendor_id", T.IntegerType(), True),
        T.StructField("pickup_datetime", T.TimestampType(), True),
        T.StructField("dropoff_datetime", T.TimestampType(), True),
        T.StructField("passenger_count", T.IntegerType(), True),
        T.StructField("pickup_longitude", T.DoubleType(), True),
        T.StructField("pickup_latitude", T.DoubleType(), True),
        T.StructField("dropoff_longitude", T.DoubleType(), True),
        T.StructField("dropoff_latitude", T.DoubleType(), True),
        T.StructField("store_and_fwd_flag", T.StringType(), True),
        T.StructField("trip_duration", T.IntegerType(), True),
        T.StructField("trip_distance", T.DoubleType(), True),
        T.StructField("fare_amount", T.DoubleType(), True),
    ]
)


@dataclass(frozen=True)
class SparkConfig:
    """Spark session configuration settings."""

    app_name: str = "NYCTaxiAnalysis"
    master: str = os.getenv("SPARK_MASTER", "local[*]")
    driver_memory: str = os.getenv("SPARK_DRIVER_MEMORY", "4g")
    executor_memory: str = os.getenv("SPARK_EXECUTOR_MEMORY", "4g")
    shuffle_partitions: int = 8

    def create_spark_session(self) -> SparkSession:
        """Create and return a configured SparkSession."""
        python_exec = os.getenv("PYSPARK_PYTHON", sys.executable)
        os.environ.setdefault("PYSPARK_PYTHON", python_exec)
        os.environ.setdefault("PYSPARK_DRIVER_PYTHON", python_exec)

        return (
            SparkSession.builder.appName(self.app_name)
            .master(self.master)
            .config("spark.driver.host", os.getenv("SPARK_DRIVER_HOST", "127.0.0.1"))
            .config("spark.pyspark.python", python_exec)
            .config("spark.pyspark.driver.python", python_exec)
            .config("spark.driver.memory", self.driver_memory)
            .config("spark.executor.memory", self.executor_memory)
            .config("spark.sql.shuffle.partitions", str(self.shuffle_partitions))
            .config("spark.sql.adaptive.enabled", "true")
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
            .config("spark.sql.execution.arrow.pyspark.enabled", "true")
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.ui.showConsoleProgress", "false")
            .getOrCreate()
        )


@dataclass(frozen=True)
class DataConfig:
    """Filesystem paths for datasets, outputs, and model artifacts."""

    data_dir: Path = Path("data")
    results_dir: Path = Path("results")
    artifacts_dir: Path = Path("artifacts")
    taxi_data_file: str = "nyc_taxi_data.csv"
    kaggle_dataset_url: str = "https://www.kaggle.com/c/nyc-taxi-trip-duration/data"

    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def default_data_path(self) -> Path:
        return self.raw_data_dir / self.taxi_data_file

    @property
    def default_model_path(self) -> Path:
        return self.artifacts_dir / "trip_duration_model"

    def create_directories(self) -> None:
        """Create required project directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.results_dir,
            self.artifacts_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
