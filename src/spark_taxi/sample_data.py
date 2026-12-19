"""Deterministic synthetic NYC taxi dataset generator for demos and tests."""

from __future__ import annotations

import random
from datetime import datetime, timedelta

from pyspark.sql import DataFrame, SparkSession

from spark_taxi.config import TAXI_SCHEMA
from spark_taxi.geo import haversine_miles_scalar

# Realistic Manhattan/Brooklyn/Queens bounding boxes
_NYC_ZONES: tuple[tuple[float, float], ...] = (
    (40.7580, -73.9855),  # Midtown / Times Square
    (40.7128, -74.0060),  # Financial District
    (40.7794, -73.9632),  # Upper East Side
    (40.7831, -73.9712),  # Upper West Side
    (40.7282, -73.9942),  # Greenwich Village
    (40.7484, -73.9857),  # Empire State / Herald Sq
    (40.7061, -73.9969),  # Brooklyn Bridge / DUMBO
    (40.7769, -73.8740),  # LaGuardia Airport
)

# Hourly weights reflecting NYC taxi demand (morning & evening peaks)
_HOUR_WEIGHTS: tuple[int, ...] = (
    2, 1, 1, 1, 1, 2,
    4, 7, 10, 9, 8, 8,
    9, 9, 10, 10, 11, 14,
    15, 13, 11, 9, 7, 4,
)


def create_sample_taxi_df(
    spark: SparkSession,
    num_records: int = 1000,
    seed: int = 42,
) -> DataFrame:
    """Generate a deterministic synthetic NYC taxi trips DataFrame."""
    rng = random.Random(seed)
    base_date = datetime(2024, 1, 1)
    hours = list(range(24))
    rows = []

    for idx in range(num_records):
        day_offset = rng.randint(0, 89)
        hour = rng.choices(hours, weights=_HOUR_WEIGHTS, k=1)[0]
        minute = rng.randint(0, 59)
        second = rng.randint(0, 59)
        pickup_time = base_date + timedelta(
            days=day_offset, hours=hour, minutes=minute, seconds=second
        )

        p_base_lat, p_base_lon = rng.choice(_NYC_ZONES)
        d_base_lat, d_base_lon = rng.choice(_NYC_ZONES)

        pickup_lat = round(p_base_lat + rng.uniform(-0.015, 0.015), 5)
        pickup_lon = round(p_base_lon + rng.uniform(-0.015, 0.015), 5)
        dropoff_lat = round(d_base_lat + rng.uniform(-0.015, 0.015), 5)
        dropoff_lon = round(d_base_lon + rng.uniform(-0.015, 0.015), 5)

        straight_miles = haversine_miles_scalar(
            pickup_lat, pickup_lon, dropoff_lat, dropoff_lon
        )
        # Road distance is typically ~1.25x-1.4x straight-line distance in Manhattan grid
        trip_distance = round(max(0.35, straight_miles * rng.uniform(1.2, 1.45)), 2)

        is_rush = hour in (8, 9, 17, 18, 19) and pickup_time.weekday() < 5
        avg_speed_mph = rng.uniform(6.5, 11.5) if is_rush else rng.uniform(11.0, 21.0)
        base_duration = (trip_distance / avg_speed_mph) * 3600.0
        trip_duration = int(max(120, min(6000, base_duration + rng.uniform(60, 300))))

        # NYC Yellow Cab-inspired fare: base $3.00 + $3.50/mile + $0.50/min slow traffic
        fare_amount = round(
            3.0 + trip_distance * 3.5 + (trip_duration / 60.0) * 0.25 + rng.uniform(0.0, 2.5),
            2,
        )

        dropoff_time = pickup_time + timedelta(seconds=trip_duration)

        rows.append(
            (
                f"trip_{idx:06d}",
                rng.randint(1, 2),
                pickup_time,
                dropoff_time,
                rng.choices([1, 2, 3, 4, 5, 6], weights=[70, 15, 6, 4, 3, 2], k=1)[0],
                pickup_lon,
                pickup_lat,
                dropoff_lon,
                dropoff_lat,
                "Y" if rng.random() < 0.02 else "N",
                trip_duration,
                trip_distance,
                fare_amount,
            )
        )

    return spark.createDataFrame(rows, schema=TAXI_SCHEMA)
