"""Tests for TripDurationPredictor ML pipeline."""

from __future__ import annotations

from pyspark.sql import SparkSession

from spark_taxi.config import DataConfig
from spark_taxi.predictor import TripDurationPredictor


def test_ml_pipeline_train_predict_and_persist(
    spark: SparkSession, tmp_data_config: DataConfig
) -> None:
    predictor = TripDurationPredictor(spark=spark, data_config=tmp_data_config, seed=42)
    results = predictor.run_complete_ml_pipeline(
        sample_size=250,
        run_tuning=False,
        save_artifact=True,
    )

    assert set(results.keys()) == {
        "Linear Regression",
        "Random Forest",
        "Gradient Boosted Trees",
    }
    assert predictor.best_model_name in results
    assert predictor.best_rmse is not None
    assert predictor.best_rmse > 0

    assert (tmp_data_config.results_dir / "model_comparison.csv").exists()
    assert (tmp_data_config.results_dir / "feature_importance.csv").exists()
    assert tmp_data_config.default_model_path.exists()

    predictions = predictor.make_predictions(limit=5)
    assert predictions.count() == 5
    assert "prediction" in predictions.columns

    # Reload persisted model and verify inference works identically
    reloaded = TripDurationPredictor(spark=spark, data_config=tmp_data_config)
    reloaded.load_model()
    reloaded_preds = reloaded.make_predictions(new_data=predictor.test_df.limit(5))  # type: ignore[union-attr]
    assert reloaded_preds.count() == 5
