"""Trip duration prediction pipeline using Apache Spark MLlib."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from spark_taxi.config import TAXI_SCHEMA, DataConfig, SparkConfig
from spark_taxi.geo import haversine_miles
from spark_taxi.sample_data import create_sample_taxi_df

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelMetrics:
    """Evaluation metrics for a trained regression model."""

    name: str
    rmse: float
    mae: float
    r2: float
    model: PipelineModel


class TripDurationPredictor:
    """Spark MLlib pipeline for predicting NYC taxi trip durations."""

    FEATURE_COLS: tuple[str, ...] = (
        "vendor_id",
        "passenger_count",
        "pickup_hour",
        "pickup_day_of_week",
        "pickup_month",
        "is_weekend",
        "is_rush_hour",
        "pickup_latitude",
        "pickup_longitude",
        "dropoff_latitude",
        "dropoff_longitude",
        "distance_miles",
        "store_and_fwd_numeric",
    )

    def __init__(
        self,
        spark: SparkSession | None = None,
        spark_config: SparkConfig | None = None,
        data_config: DataConfig | None = None,
        seed: int = 42,
    ) -> None:
        self._owns_spark = spark is None
        self.spark_config = spark_config or SparkConfig(app_name="NYCTaxiML")
        self.data_config = data_config or DataConfig()
        self.seed = seed
        self.spark: SparkSession = spark or self.spark_config.create_spark_session()
        self.data_config.create_directories()

        self.df: DataFrame | None = None
        self.train_df: DataFrame | None = None
        self.test_df: DataFrame | None = None
        self.model: PipelineModel | None = None
        self.best_model_name: str | None = None
        self.best_rmse: float | None = None
        self._trained_results: dict[str, ModelMetrics] = {}

    def __enter__(self) -> TripDurationPredictor:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def load_and_prepare_data(
        self,
        file_path: str | Path | None = None,
        sample_size: int = 1000,
    ) -> DataFrame:
        """Load dataset (or generate synthetic sample), engineer features, and split."""
        target = Path(file_path) if file_path is not None else self.data_config.default_data_path

        if not target.exists():
            logger.info(
                "Data file not found at %s; generating %d synthetic trips for ML.",
                target,
                sample_size,
            )
            raw_df = create_sample_taxi_df(self.spark, num_records=sample_size, seed=self.seed)
        elif target.suffix.lower() == ".parquet":
            raw_df = self.spark.read.parquet(str(target))
        else:
            raw_df = self.spark.read.csv(str(target), header=True, schema=TAXI_SCHEMA)

        self.df = self._prepare_features(raw_df)
        self.train_df, self.test_df = self.df.randomSplit([0.8, 0.2], seed=self.seed)
        return self.df

    def _prepare_features(self, raw_df: DataFrame) -> DataFrame:
        """Add temporal and geospatial features and filter invalid trips."""
        df = (
            raw_df.withColumn("pickup_hour", F.hour("pickup_datetime"))
            .withColumn("pickup_day_of_week", F.dayofweek("pickup_datetime"))
            .withColumn("pickup_month", F.month("pickup_datetime"))
            .withColumn(
                "is_weekend",
                F.when(F.col("pickup_day_of_week").isin(1, 7), F.lit(1)).otherwise(F.lit(0)),
            )
            .withColumn(
                "is_rush_hour",
                F.when(
                    (F.col("is_weekend") == 0)
                    & (F.col("pickup_hour").isin(8, 9, 17, 18, 19)),
                    F.lit(1),
                ).otherwise(F.lit(0)),
            )
            .withColumn("distance_miles", haversine_miles())
            .withColumn(
                "store_and_fwd_numeric",
                F.when(F.col("store_and_fwd_flag") == "Y", F.lit(1)).otherwise(F.lit(0)),
            )
        )

        return df.filter(
            (F.col("trip_duration") > 60)
            & (F.col("trip_duration") < 7200)
            & (F.col("passenger_count") > 0)
            & (F.col("passenger_count") <= 6)
            & F.col("pickup_latitude").between(40.5, 41.0)
            & F.col("pickup_longitude").between(-74.5, -73.5)
            & F.col("dropoff_latitude").between(40.5, 41.0)
            & F.col("dropoff_longitude").between(-74.5, -73.5)
        )

    def _require_splits(self) -> tuple[DataFrame, DataFrame]:
        if self.train_df is None or self.test_df is None:
            raise RuntimeError(
                "Data not prepared. Call load_and_prepare_data() before training."
            )
        return self.train_df, self.test_df

    def _evaluate(self, predictions: DataFrame) -> tuple[float, float, float]:
        rmse = float(
            RegressionEvaluator(
                labelCol="trip_duration", predictionCol="prediction", metricName="rmse"
            ).evaluate(predictions)
        )
        mae = float(
            RegressionEvaluator(
                labelCol="trip_duration", predictionCol="prediction", metricName="mae"
            ).evaluate(predictions)
        )
        r2 = float(
            RegressionEvaluator(
                labelCol="trip_duration", predictionCol="prediction", metricName="r2"
            ).evaluate(predictions)
        )
        return rmse, mae, r2

    def train_models(self) -> dict[str, ModelMetrics]:
        """Train and evaluate Linear Regression, Random Forest, and GBT models."""
        train_data, test_data = self._require_splits()

        assembler = VectorAssembler(
            inputCols=list(self.FEATURE_COLS),
            outputCol="features",
        )
        scaler = StandardScaler(
            inputCol="features",
            outputCol="scaled_features",
            withStd=True,
            withMean=True,
        )

        pipelines: dict[str, Pipeline] = {
            "Linear Regression": Pipeline(
                stages=[
                    assembler,
                    scaler,
                    LinearRegression(
                        featuresCol="scaled_features",
                        labelCol="trip_duration",
                        predictionCol="prediction",
                    ),
                ]
            ),
            "Random Forest": Pipeline(
                stages=[
                    assembler,
                    RandomForestRegressor(
                        featuresCol="features",
                        labelCol="trip_duration",
                        predictionCol="prediction",
                        numTrees=20,
                        maxDepth=8,
                        seed=self.seed,
                    ),
                ]
            ),
            "Gradient Boosted Trees": Pipeline(
                stages=[
                    assembler,
                    GBTRegressor(
                        featuresCol="features",
                        labelCol="trip_duration",
                        predictionCol="prediction",
                        maxIter=20,
                        maxDepth=5,
                        seed=self.seed,
                    ),
                ]
            ),
        }

        results: dict[str, ModelMetrics] = {}
        for name, pipeline in pipelines.items():
            fitted = pipeline.fit(train_data)
            predictions = fitted.transform(test_data)
            rmse, mae, r2 = self._evaluate(predictions)
            results[name] = ModelMetrics(
                name=name, rmse=rmse, mae=mae, r2=r2, model=fitted
            )
            logger.info("%s -> RMSE: %.2fs | MAE: %.2fs | R2: %.4f", name, rmse, mae, r2)

        self._trained_results = results
        best_metrics = min(results.values(), key=lambda m: m.rmse)
        self.model = best_metrics.model
        self.best_model_name = best_metrics.name
        self.best_rmse = best_metrics.rmse

        self._save_model_comparison(results)
        return results

    def hyperparameter_tuning(self, num_folds: int = 3) -> ModelMetrics:
        """Tune Random Forest hyperparameters via cross-validation and keep if better."""
        train_data, test_data = self._require_splits()

        assembler = VectorAssembler(
            inputCols=list(self.FEATURE_COLS),
            outputCol="features",
        )
        rf = RandomForestRegressor(
            featuresCol="features",
            labelCol="trip_duration",
            predictionCol="prediction",
            seed=self.seed,
        )
        pipeline = Pipeline(stages=[assembler, rf])

        param_grid = (
            ParamGridBuilder()
            .addGrid(rf.numTrees, [15, 30])
            .addGrid(rf.maxDepth, [6, 10])
            .build()
        )
        evaluator = RegressionEvaluator(
            labelCol="trip_duration",
            predictionCol="prediction",
            metricName="rmse",
        )
        cv = CrossValidator(
            estimator=pipeline,
            estimatorParamMaps=param_grid,
            evaluator=evaluator,
            numFolds=num_folds,
            parallelism=2,
            seed=self.seed,
        )

        cv_model = cv.fit(train_data)
        tuned_pipeline: PipelineModel = cv_model.bestModel  # type: ignore[assignment]
        predictions = tuned_pipeline.transform(test_data)
        rmse, mae, r2 = self._evaluate(predictions)

        tuned_metrics = ModelMetrics(
            name="Random Forest (Tuned)",
            rmse=rmse,
            mae=mae,
            r2=r2,
            model=tuned_pipeline,
        )
        self._trained_results[tuned_metrics.name] = tuned_metrics

        if self.best_rmse is None or rmse < self.best_rmse:
            self.model = tuned_pipeline
            self.best_model_name = tuned_metrics.name
            self.best_rmse = rmse

        self._save_model_comparison(self._trained_results)
        return tuned_metrics

    def feature_importance_analysis(self) -> DataFrame | None:
        """Extract feature importances from the best tree-based model."""
        tree_model = self._find_tree_stage(self.model)
        if tree_model is None:
            for candidate in ("Random Forest (Tuned)", "Gradient Boosted Trees", "Random Forest"):
                if candidate in self._trained_results:
                    tree_model = self._find_tree_stage(self._trained_results[candidate].model)
                    if tree_model is not None:
                        break

        if tree_model is None:
            logger.warning("No tree-based model available for feature importance analysis.")
            return None

        importances = tree_model.featureImportances.toArray()
        rows = [
            (feature, float(importance))
            for feature, importance in zip(self.FEATURE_COLS, importances, strict=True)
        ]
        schema = T.StructType(
            [
                T.StructField("feature", T.StringType(), False),
                T.StructField("importance", T.DoubleType(), False),
            ]
        )
        importance_df = self.spark.createDataFrame(rows, schema=schema).orderBy(
            F.desc("importance")
        )
        self._save_dataframe(importance_df, "feature_importance")
        return importance_df

    @staticmethod
    def _find_tree_stage(pipeline_model: PipelineModel | None) -> Any | None:
        if pipeline_model is None:
            return None
        for stage in pipeline_model.stages:
            if hasattr(stage, "featureImportances"):
                return stage
        return None

    def make_predictions(
        self,
        new_data: DataFrame | None = None,
        limit: int = 10,
    ) -> DataFrame:
        """Run inference on unseen test data (or provided DataFrame)."""
        if self.model is None:
            raise RuntimeError("No trained model available. Call train_models() first.")

        target_df = new_data
        if target_df is None:
            if self.test_df is None:
                raise RuntimeError("No test split available.")
            target_df = self.test_df.limit(limit)

        return self.model.transform(target_df)

    def save_model(self, path: str | Path | None = None) -> Path:
        """Persist the selected PipelineModel to disk."""
        if self.model is None:
            raise RuntimeError("No trained model to save.")
        target = Path(path) if path is not None else self.data_config.default_model_path
        self.model.write().overwrite().save(str(target))
        logger.info("Saved best model (%s) to %s", self.best_model_name, target)
        return target

    def load_model(self, path: str | Path | None = None) -> PipelineModel:
        """Load a previously saved PipelineModel from disk."""
        target = Path(path) if path is not None else self.data_config.default_model_path
        self.model = PipelineModel.load(str(target))
        return self.model

    def _save_model_comparison(self, results: dict[str, ModelMetrics]) -> None:
        rows = [(m.name, m.rmse, m.mae, m.r2) for m in results.values()]
        schema = T.StructType(
            [
                T.StructField("model", T.StringType(), False),
                T.StructField("rmse", T.DoubleType(), False),
                T.StructField("mae", T.DoubleType(), False),
                T.StructField("r2", T.DoubleType(), False),
            ]
        )
        comparison_df = self.spark.createDataFrame(rows, schema=schema).orderBy("rmse")
        self._save_dataframe(comparison_df, "model_comparison")

    def _save_dataframe(self, dataframe: DataFrame, filename: str) -> Path:
        output_path = self.data_config.results_dir / f"{filename}.csv"
        pd.DataFrame(dataframe.toPandas()).to_csv(output_path, index=False)
        logger.info("Saved ML results to %s", output_path)
        return output_path

    def run_complete_ml_pipeline(
        self,
        file_path: str | Path | None = None,
        sample_size: int = 1000,
        run_tuning: bool = True,
        save_artifact: bool = True,
    ) -> dict[str, ModelMetrics]:
        """Run end-to-end training, optional tuning, importance analysis, and persistence."""
        self.load_and_prepare_data(file_path=file_path, sample_size=sample_size)
        results = self.train_models()
        if run_tuning:
            self.hyperparameter_tuning()
        self.feature_importance_analysis()
        self.make_predictions()
        if save_artifact:
            self.save_model()
        return results

    def stop(self) -> None:
        """Stop the Spark session if owned by this predictor."""
        if self._owns_spark and self.spark is not None:
            self.spark.stop()
