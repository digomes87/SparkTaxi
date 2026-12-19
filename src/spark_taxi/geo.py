"""Geospatial helpers for distance calculations."""

from __future__ import annotations

import math

from pyspark.sql import Column
from pyspark.sql import functions as F

EARTH_RADIUS_MILES = 3958.7613


def haversine_miles_scalar(
    pickup_lat: float,
    pickup_lon: float,
    dropoff_lat: float,
    dropoff_lon: float,
) -> float:
    """Compute great-circle distance in miles between two lat/lon points."""
    lat1, lon1, lat2, lon2 = map(
        math.radians, (pickup_lat, pickup_lon, dropoff_lat, dropoff_lon)
    )
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_MILES * math.asin(math.sqrt(min(1.0, a)))


def haversine_miles(
    pickup_lat_col: str = "pickup_latitude",
    pickup_lon_col: str = "pickup_longitude",
    dropoff_lat_col: str = "dropoff_latitude",
    dropoff_lon_col: str = "dropoff_longitude",
) -> Column:
    """Spark SQL expression for great-circle Haversine distance in miles."""
    lat1 = F.radians(F.col(pickup_lat_col))
    lon1 = F.radians(F.col(pickup_lon_col))
    lat2 = F.radians(F.col(dropoff_lat_col))
    lon2 = F.radians(F.col(dropoff_lon_col))

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        F.pow(F.sin(dlat / F.lit(2.0)), 2)
        + F.cos(lat1) * F.cos(lat2) * F.pow(F.sin(dlon / F.lit(2.0)), 2)
    )
    clamped = F.least(F.lit(1.0), a)
    return F.lit(2.0 * EARTH_RADIUS_MILES) * F.asin(F.sqrt(clamped))
