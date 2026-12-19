"""NYC Taxi Data Analysis and Trip Duration Prediction with Apache Spark."""

from spark_taxi.analysis import NYCTaxiAnalyzer
from spark_taxi.config import DataConfig, SparkConfig
from spark_taxi.predictor import TripDurationPredictor
from spark_taxi.visualization import TaxiDataVisualizer

__all__ = [
    "DataConfig",
    "NYCTaxiAnalyzer",
    "SparkConfig",
    "TaxiDataVisualizer",
    "TripDurationPredictor",
]
