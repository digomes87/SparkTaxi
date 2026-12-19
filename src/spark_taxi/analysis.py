"""NYC Taxi data analysis module powered by Apache Spark."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from spark_taxi.config import TAXI_SCHEMA, DataConfig, SparkConfig
from spark_taxi.sample_data import create_sample_taxi_df

logger = logging.getLogger(__name__)


class NYCTaxiAnalyzer:
    """Analyzer for NYC taxi temporal patterns, trip metrics, and popular routes."""

    def __init__(
        self,
        spark: SparkSession | None = None,
        spark_config: SparkConfig | None = None,
        data_config: DataConfig | None = None,
    ) -> None:
        self._owns_spark = spark is None
        self.spark_config = spark_config or SparkConfig()
        self.data_config = data_config or DataConfig()
        self.spark: SparkSession = spark or self.spark_config.create_spark_session()
        self.data_config.create_directories()
        self.df: DataFrame | None = None

    def __enter__(self) -> NYCTaxiAnalyzer:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def load_data(
        self,
        file_path: str | Path | None = None,
        sample_size: int = 1000,
        seed: int = 42,
    ) -> DataFrame:
        """Load taxi data from CSV or Parquet, falling back to synthetic sample data."""
        target = Path(file_path) if file_path is not None else self.data_config.default_data_path

        if not target.exists():
            logger.info(
                "Data file not found at %s; generating %d synthetic trips.",
                target,
                sample_size,
            )
            self.df = create_sample_taxi_df(self.spark, num_records=sample_size, seed=seed)
            return self.df

        if target.suffix.lower() == ".parquet":
            self.df = self.spark.read.parquet(str(target))
        else:
            self.df = self.spark.read.csv(str(target), header=True, schema=TAXI_SCHEMA)

        logger.info("Loaded dataset from %s (%d records).", target, self.df.count())
        return self.df

    def _require_df(self) -> DataFrame:
        if self.df is None:
            raise RuntimeError("No data loaded. Call load_data() before running analyses.")
        return self.df

    def analyze_temporal_patterns(self) -> tuple[DataFrame, DataFrame]:
        """Analyze trip distributions by hour of day and day of week."""
        df = self._require_df()
        df_with_time = (
            df.withColumn("hour", F.hour("pickup_datetime"))
            .withColumn("day_of_week", F.dayofweek("pickup_datetime"))
            .withColumn("month", F.month("pickup_datetime"))
        )

        hourly_trips = df_with_time.groupBy("hour").count().orderBy("hour")
        daily_trips = df_with_time.groupBy("day_of_week").count().orderBy("day_of_week")

        self._save_dataframe(hourly_trips, "hourly_trips")
        self._save_dataframe(daily_trips, "daily_trips")
        return hourly_trips, daily_trips

    def analyze_distance_duration_relationship(
        self,
        max_sample_rows: int = 5000,
    ) -> tuple[DataFrame, pd.DataFrame]:
        """Analyze distance, duration, fare, speed, and Spark-computed correlations."""
        df = self._require_df()
        clean_df = df.filter(
            (F.col("trip_distance") > 0)
            & (F.col("trip_duration") > 0)
            & (F.col("fare_amount") > 0)
        )

        speed_df = clean_df.withColumn(
            "speed_mph",
            F.col("trip_distance") / (F.col("trip_duration") / F.lit(3600.0)),
        )

        # Compute Pearson correlation matrix natively in Spark (scales without driver OOM)
        metric_cols = ["trip_distance", "trip_duration", "fare_amount"]
        corr_rows: dict[str, dict[str, float]] = {}
        for col_a in metric_cols:
            corr_rows[col_a] = {}
            for col_b in metric_cols:
                value = 1.0 if col_a == col_b else float(clean_df.stat.corr(col_a, col_b))
                corr_rows[col_a][col_b] = round(value, 6)

        correlation_matrix = pd.DataFrame(corr_rows, index=metric_cols)[metric_cols]
        correlation_path = self.data_config.results_dir / "correlation_matrix.csv"
        correlation_matrix.to_csv(correlation_path)

        # Export bounded sample for downstream plotting
        sample_df = speed_df.select(
            "trip_distance", "trip_duration", "fare_amount", "speed_mph"
        ).limit(max_sample_rows)
        self._save_dataframe(sample_df, "distance_duration_analysis")

        return speed_df, correlation_matrix

    def analyze_popular_routes(
        self,
        top_n: int = 10,
    ) -> tuple[DataFrame, DataFrame, DataFrame]:
        """Identify top pickup zones, dropoff zones, and origin-destination routes."""
        df = self._require_df()
        df_with_zones = df.withColumn(
            "pickup_zone",
            F.concat_ws(
                ",",
                F.round(F.col("pickup_latitude"), 2).cast("string"),
                F.round(F.col("pickup_longitude"), 2).cast("string"),
            ),
        ).withColumn(
            "dropoff_zone",
            F.concat_ws(
                ",",
                F.round(F.col("dropoff_latitude"), 2).cast("string"),
                F.round(F.col("dropoff_longitude"), 2).cast("string"),
            ),
        )

        popular_pickups = (
            df_with_zones.groupBy("pickup_zone")
            .count()
            .orderBy(F.desc("count"))
            .limit(top_n)
        )
        popular_dropoffs = (
            df_with_zones.groupBy("dropoff_zone")
            .count()
            .orderBy(F.desc("count"))
            .limit(top_n)
        )
        popular_routes = (
            df_with_zones.groupBy("pickup_zone", "dropoff_zone")
            .count()
            .orderBy(F.desc("count"))
            .limit(top_n)
        )

        self._save_dataframe(popular_pickups, "popular_pickups")
        self._save_dataframe(popular_dropoffs, "popular_dropoffs")
        self._save_dataframe(popular_routes, "popular_routes")
        return popular_pickups, popular_dropoffs, popular_routes

    def generate_summary_report(self) -> dict[str, Any]:
        """Compute dataset-wide KPIs and save them to results/trip_summary.csv."""
        df = self._require_df()
        clean_df = df.filter(
            (F.col("trip_distance") > 0)
            & (F.col("trip_duration") > 0)
            & (F.col("fare_amount") > 0)
        ).withColumn(
            "speed_mph",
            F.col("trip_distance") / (F.col("trip_duration") / F.lit(3600.0)),
        )

        stats = clean_df.agg(
            F.count("*").alias("total_trips"),
            F.min("pickup_datetime").alias("start_date"),
            F.max("pickup_datetime").alias("end_date"),
            F.avg("trip_distance").alias("avg_distance"),
            F.stddev("trip_distance").alias("std_distance"),
            F.min("trip_distance").alias("min_distance"),
            F.max("trip_distance").alias("max_distance"),
            F.avg("trip_duration").alias("avg_duration_sec"),
            F.stddev("trip_duration").alias("std_duration_sec"),
            F.min("trip_duration").alias("min_duration_sec"),
            F.max("trip_duration").alias("max_duration_sec"),
            F.avg("fare_amount").alias("avg_fare"),
            F.stddev("fare_amount").alias("std_fare"),
            F.min("fare_amount").alias("min_fare"),
            F.max("fare_amount").alias("max_fare"),
            F.avg("speed_mph").alias("avg_speed_mph"),
            F.stddev("speed_mph").alias("std_speed_mph"),
            F.min("speed_mph").alias("min_speed_mph"),
            F.max("speed_mph").alias("max_speed_mph"),
        ).collect()[0]

        avg_distance = float(stats["avg_distance"] or 0.0)
        avg_fare = float(stats["avg_fare"] or 0.0)
        summary: dict[str, Any] = {
            "total_trips": int(stats["total_trips"]),
            "start_date": str(stats["start_date"]),
            "end_date": str(stats["end_date"]),
            "avg_distance": round(avg_distance, 4),
            "std_distance": round(float(stats["std_distance"] or 0.0), 4),
            "min_distance": round(float(stats["min_distance"] or 0.0), 4),
            "max_distance": round(float(stats["max_distance"] or 0.0), 4),
            "avg_duration_sec": round(float(stats["avg_duration_sec"] or 0.0), 2),
            "std_duration_sec": round(float(stats["std_duration_sec"] or 0.0), 2),
            "min_duration_sec": round(float(stats["min_duration_sec"] or 0.0), 2),
            "max_duration_sec": round(float(stats["max_duration_sec"] or 0.0), 2),
            "avg_fare": round(avg_fare, 4),
            "std_fare": round(float(stats["std_fare"] or 0.0), 4),
            "min_fare": round(float(stats["min_fare"] or 0.0), 4),
            "max_fare": round(float(stats["max_fare"] or 0.0), 4),
            "avg_speed_mph": round(float(stats["avg_speed_mph"] or 0.0), 4),
            "std_speed_mph": round(float(stats["std_speed_mph"] or 0.0), 4),
            "min_speed_mph": round(float(stats["min_speed_mph"] or 0.0), 4),
            "max_speed_mph": round(float(stats["max_speed_mph"] or 0.0), 4),
            "fare_per_mile": round(avg_fare / avg_distance, 4) if avg_distance > 0 else 0.0,
        }

        summary_path = self.data_config.results_dir / "trip_summary.csv"
        pd.DataFrame([summary]).to_csv(summary_path, index=False)
        return summary

    def _save_dataframe(self, dataframe: DataFrame, filename: str) -> Path:
        """Persist a small aggregated Spark DataFrame to results/<filename>.csv."""
        output_path = self.data_config.results_dir / f"{filename}.csv"
        pd.DataFrame(dataframe.toPandas()).to_csv(output_path, index=False)
        logger.info("Saved results to %s", output_path)
        return output_path

    def run_complete_analysis(
        self,
        file_path: str | Path | None = None,
        sample_size: int = 1000,
    ) -> dict[str, Any]:
        """Run the full analysis pipeline and return summary KPIs."""
        self.load_data(file_path=file_path, sample_size=sample_size)
        summary = self.generate_summary_report()
        self.analyze_temporal_patterns()
        self.analyze_distance_duration_relationship()
        self.analyze_popular_routes()
        return summary

    def stop(self) -> None:
        """Stop the Spark session if owned by this analyzer."""
        if self._owns_spark and self.spark is not None:
            self.spark.stop()
