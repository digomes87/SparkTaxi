"""Tests for geospatial Haversine distance calculations."""

from __future__ import annotations

import pytest
from pyspark.sql import SparkSession

from spark_taxi.geo import haversine_miles, haversine_miles_scalar


def test_haversine_zero_distance() -> None:
    assert haversine_miles_scalar(40.7580, -73.9855, 40.7580, -73.9855) == pytest.approx(
        0.0, abs=1e-9
    )


def test_haversine_known_nyc_distance() -> None:
    # Times Square (40.7580, -73.9855) to Financial District (40.7128, -74.0060) ~ 3.30 miles
    distance = haversine_miles_scalar(40.7580, -73.9855, 40.7128, -74.0060)
    assert 3.1 <= distance <= 3.5


def test_haversine_spark_matches_scalar(spark: SparkSession) -> None:
    rows = [
        (40.7580, -73.9855, 40.7128, -74.0060),
        (40.7794, -73.9632, 40.7769, -73.8740),
        (40.7500, -73.9800, 40.7500, -73.9800),
    ]
    df = spark.createDataFrame(
        rows,
        ["pickup_latitude", "pickup_longitude", "dropoff_latitude", "dropoff_longitude"],
    )
    computed = [
        row["dist"] for row in df.select(haversine_miles().alias("dist")).collect()
    ]
    expected = [haversine_miles_scalar(*r) for r in rows]

    for got, exp in zip(computed, expected, strict=True):
        assert got == pytest.approx(exp, rel=1e-5, abs=1e-6)
