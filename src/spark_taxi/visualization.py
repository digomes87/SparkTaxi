"""Data-driven visualization module reading real Spark analysis outputs."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Rectangle

logger = logging.getLogger(__name__)

_DAY_NAMES: dict[int, str] = {
    1: "Sun",
    2: "Mon",
    3: "Tue",
    4: "Wed",
    5: "Thu",
    6: "Fri",
    7: "Sat",
}


class TaxiDataVisualizer:
    """Generates PNG charts directly from CSV outputs produced by Spark analyses."""

    def __init__(
        self,
        results_dir: str | Path = "results",
        output_dir: str | Path | None = None,
    ) -> None:
        self.results_dir = Path(results_dir)
        self.output_dir = Path(output_dir) if output_dir is not None else self.results_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_style("whitegrid")

    def _read_csv(self, filename: str, index_col: int | None = None) -> pd.DataFrame:
        path = self.results_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Expected analysis output '{path}' not found. Run analysis first."
            )
        return pd.read_csv(path, index_col=index_col)

    def create_temporal_analysis(self) -> Path:
        """Plot hourly and day-of-week trip distributions from Spark results."""
        hourly_df = self._read_csv("hourly_trips.csv").sort_values("hour")
        daily_df = self._read_csv("daily_trips.csv").sort_values("day_of_week")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        peak_idx = int(hourly_df["count"].idxmax())
        peak_hour = int(hourly_df.loc[peak_idx, "hour"])
        colors = [
            "#d62728" if int(h) == peak_hour else "#4c72b0" for h in hourly_df["hour"]
        ]
        ax1.bar(hourly_df["hour"], hourly_df["count"], color=colors, alpha=0.85, edgecolor="black")
        ax1.set_xlabel("Hour of Day", fontsize=12, fontweight="bold")
        ax1.set_ylabel("Number of Trips", fontsize=12, fontweight="bold")
        ax1.set_title(
            f"Hourly Trip Distribution (Peak at {peak_hour:02d}:00)",
            fontsize=13,
            fontweight="bold",
        )
        ax1.set_xticks(hourly_df["hour"])

        day_labels = [_DAY_NAMES.get(int(d), str(d)) for d in daily_df["day_of_week"]]
        ax2.bar(day_labels, daily_df["count"], color="#55a868", alpha=0.85, edgecolor="black")
        ax2.set_xlabel("Day of Week", fontsize=12, fontweight="bold")
        ax2.set_ylabel("Number of Trips", fontsize=12, fontweight="bold")
        ax2.set_title("Trips by Day of Week", fontsize=13, fontweight="bold")

        plt.tight_layout()
        output_path = self.output_dir / "temporal_analysis.png"
        plt.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved %s", output_path)
        return output_path

    def create_correlation_analysis(self) -> Path:
        """Plot correlation matrix heatmap and pairwise strength bars."""
        corr_df = self._read_csv("correlation_matrix.csv", index_col=0)
        pretty_names = {
            "trip_distance": "Distance",
            "trip_duration": "Duration",
            "fare_amount": "Fare",
        }
        corr_df = corr_df.rename(index=pretty_names, columns=pretty_names)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        mask = np.triu(np.ones_like(corr_df.values, dtype=bool))
        sns.heatmap(
            corr_df,
            mask=mask,
            annot=True,
            fmt=".3f",
            cmap="RdYlBu_r",
            vmin=-1,
            vmax=1,
            center=0,
            square=True,
            ax=ax1,
            cbar_kws={"shrink": 0.8},
        )
        ax1.set_title("Trip Metrics Correlation Matrix", fontsize=13, fontweight="bold")

        pairs = [
            ("Distance - Fare", float(corr_df.loc["Distance", "Fare"])),
            ("Distance - Duration", float(corr_df.loc["Distance", "Duration"])),
            ("Duration - Fare", float(corr_df.loc["Duration", "Fare"])),
        ]
        labels = [p[0] for p in pairs]
        values = [p[1] for p in pairs]
        bar_colors = [
            "#2ca02c" if abs(v) >= 0.7 else "#ff7f0e" if abs(v) >= 0.3 else "#d62728"
            for v in values
        ]
        ax2.barh(labels, values, color=bar_colors, alpha=0.85, edgecolor="black")
        ax2.set_xlabel("Pearson Correlation", fontsize=12, fontweight="bold")
        ax2.set_title("Correlation Strength Analysis", fontsize=13, fontweight="bold")
        ax2.set_xlim(-0.1, 1.05)
        for idx, val in enumerate(values):
            ax2.text(val + 0.02, idx, f"{val:.3f}", va="center", fontweight="bold")

        plt.tight_layout()
        output_path = self.output_dir / "correlation_analysis.png"
        plt.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved %s", output_path)
        return output_path

    def create_statistical_overview(self) -> Path:
        """Plot trip summary metrics, real speed histogram, and distance vs fare."""
        summary = self._read_csv("trip_summary.csv").iloc[0]
        trips_df = self._read_csv("distance_duration_analysis.csv")

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 11))

        metrics = ["Distance\n(miles)", "Duration\n(min)", "Fare\n($)", "Speed\n(mph)"]
        means = [
            float(summary["avg_distance"]),
            float(summary["avg_duration_sec"]) / 60.0,
            float(summary["avg_fare"]),
            float(summary["avg_speed_mph"]),
        ]
        stds = [
            float(summary["std_distance"]),
            float(summary["std_duration_sec"]) / 60.0,
            float(summary["std_fare"]),
            float(summary["std_speed_mph"]),
        ]
        ax1.bar(
            metrics,
            means,
            yerr=stds,
            capsize=5,
            color=["#4c72b0", "#55a868", "#c44e52", "#8172b3"],
            alpha=0.85,
            edgecolor="black",
        )
        ax1.set_title("Trip Metrics Overview (Mean ± Std)", fontsize=13, fontweight="bold")
        ax1.set_ylabel("Value", fontsize=11, fontweight="bold")

        speeds = trips_df["speed_mph"].dropna()
        ax2.hist(speeds, bins=25, color="#4c72b0", alpha=0.75, edgecolor="black")
        ax2.axvline(
            float(summary["avg_speed_mph"]),
            color="#d62728",
            linestyle="--",
            linewidth=2,
            label=f"Mean ({float(summary['avg_speed_mph']):.2f} mph)",
        )
        ax2.set_xlabel("Speed (mph)", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Frequency", fontsize=11, fontweight="bold")
        ax2.set_title("Observed Speed Distribution", fontsize=13, fontweight="bold")
        ax2.legend()

        ax3.scatter(
            trips_df["trip_distance"],
            trips_df["fare_amount"],
            alpha=0.45,
            s=25,
            color="#2ca02c",
            edgecolors="none",
        )
        if len(trips_df) >= 2:
            slope, intercept = np.polyfit(trips_df["trip_distance"], trips_df["fare_amount"], 1)
            xs = np.linspace(trips_df["trip_distance"].min(), trips_df["trip_distance"].max(), 50)
            ax3.plot(
                xs,
                slope * xs + intercept,
                "r--",
                linewidth=2,
                label=f"Fare = {slope:.2f} × Dist + {intercept:.2f}",
            )
            ax3.legend()
        ax3.set_xlabel("Trip Distance (miles)", fontsize=11, fontweight="bold")
        ax3.set_ylabel("Fare Amount ($)", fontsize=11, fontweight="bold")
        ax3.set_title("Distance vs Fare Relationship", fontsize=13, fontweight="bold")

        durations_min = trips_df["trip_duration"] / 60.0
        ax4.hist(durations_min, bins=25, color="#8172b3", alpha=0.75, edgecolor="black")
        ax4.axvline(
            float(summary["avg_duration_sec"]) / 60.0,
            color="#d62728",
            linestyle="--",
            linewidth=2,
            label=f"Mean ({float(summary['avg_duration_sec']) / 60.0:.1f} min)",
        )
        ax4.set_xlabel("Trip Duration (minutes)", fontsize=11, fontweight="bold")
        ax4.set_ylabel("Frequency", fontsize=11, fontweight="bold")
        ax4.set_title("Observed Duration Distribution", fontsize=13, fontweight="bold")
        ax4.legend()

        plt.tight_layout()
        output_path = self.output_dir / "statistical_overview.png"
        plt.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved %s", output_path)
        return output_path

    def create_kpi_dashboard(self) -> Path:
        """Render KPI dashboard using real aggregated metrics from Spark outputs."""
        summary = self._read_csv("trip_summary.csv").iloc[0]
        corr_df = self._read_csv("correlation_matrix.csv", index_col=0)
        hourly_df = self._read_csv("hourly_trips.csv")

        peak_row = hourly_df.loc[hourly_df["count"].idxmax()]
        peak_hour = int(peak_row["hour"])
        peak_count = int(peak_row["count"])
        dist_fare_corr = float(corr_df.loc["trip_distance", "fare_amount"])
        dist_dur_corr = float(corr_df.loc["trip_distance", "trip_duration"])

        fig = plt.figure(figsize=(16, 8))
        gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.1], hspace=0.25)
        fig.suptitle(
            "NYC Taxi Analytics - Key Performance Indicators",
            fontsize=18,
            fontweight="bold",
            y=0.97,
        )

        top_ax = fig.add_subplot(gs[0])
        top_ax.axis("off")
        cards = [
            ("Total Trips", f"{int(summary['total_trips']):,}", "", "#d6e9f8"),
            ("Avg Distance", f"{float(summary['avg_distance']):.2f}", "miles", "#d9f2d9"),
            ("Avg Duration", f"{float(summary['avg_duration_sec']) / 60.0:.1f}", "min", "#fff2cc"),
            ("Avg Speed", f"{float(summary['avg_speed_mph']):.2f}", "mph", "#f8d7da"),
            (
                "Avg Fare",
                f"${float(summary['avg_fare']):.2f}",
                f"${float(summary['fare_per_mile']):.2f}/mi",
                "#e8daef",
            ),
        ]
        for idx, (label, val, sub, color) in enumerate(cards):
            x = 0.04 + idx * 0.19
            rect = Rectangle(
                (x, 0.2),
                0.16,
                0.62,
                transform=top_ax.transAxes,
                facecolor=color,
                edgecolor="black",
                linewidth=1.5,
            )
            top_ax.add_patch(rect)
            top_ax.text(
                x + 0.08, 0.62, val, ha="center", va="center", fontsize=15, fontweight="bold",
                transform=top_ax.transAxes,
            )
            top_ax.text(
                x + 0.08, 0.40, sub, ha="center", va="center", fontsize=10,
                transform=top_ax.transAxes,
            )
            top_ax.text(
                x + 0.08, 0.10, label, ha="center", va="center", fontsize=11, fontweight="bold",
                transform=top_ax.transAxes,
            )

        bottom_ax = fig.add_subplot(gs[1])
        bottom_ax.axis("off")
        highlights = [
            f"Date range: {summary['start_date']} to {summary['end_date']}",
            f"Peak demand hour: {peak_hour:02d}:00 ({peak_count:,} trips)",
            f"Distance-Fare correlation: {dist_fare_corr:.3f}",
            f"Distance-Duration correlation: {dist_dur_corr:.3f}",
            (
                f"Speed range: {float(summary['min_speed_mph']):.2f} - "
                f"{float(summary['max_speed_mph']):.2f} mph"
            ),
        ]
        for idx, line in enumerate(highlights):
            bottom_ax.text(
                0.06,
                0.84 - idx * 0.17,
                f"• {line}",
                ha="left",
                va="center",
                fontsize=12,
                transform=bottom_ax.transAxes,
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f4f6f7", "alpha": 0.9},
            )

        output_path = self.output_dir / "kpi_dashboard.png"
        plt.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved %s", output_path)
        return output_path

    def create_model_performance(self) -> Path | None:
        """Plot ML model comparison and feature importances if ML outputs exist."""
        comp_path = self.results_dir / "model_comparison.csv"
        imp_path = self.results_dir / "feature_importance.csv"
        if not comp_path.exists():
            logger.info("Skipping model performance chart (%s not found).", comp_path)
            return None

        comp_df = pd.read_csv(comp_path).sort_values("rmse")
        has_imp = imp_path.exists()
        cols = 2 if has_imp else 1
        fig, axes = plt.subplots(1, cols, figsize=(15 if has_imp else 8, 6))
        ax1 = axes[0] if has_imp else axes

        ax1.barh(comp_df["model"], comp_df["rmse"], color="#4c72b0", alpha=0.85, edgecolor="black")
        ax1.set_xlabel("RMSE (seconds, lower is better)", fontsize=11, fontweight="bold")
        ax1.set_title("Model Comparison (RMSE & R²)", fontsize=13, fontweight="bold")
        for idx, row in enumerate(comp_df.itertuples()):
            ax1.text(
                float(row.rmse) + 2,
                idx,
                f"{float(row.rmse):.1f}s (R²={float(row.r2):.3f})",
                va="center",
                fontsize=9,
                fontweight="bold",
            )

        if has_imp:
            ax2 = axes[1]
            imp_df = pd.read_csv(imp_path).head(10).sort_values("importance")
            ax2.barh(
                imp_df["feature"],
                imp_df["importance"],
                color="#55a868",
                alpha=0.85,
                edgecolor="black",
            )
            ax2.set_xlabel("Importance", fontsize=11, fontweight="bold")
            ax2.set_title("Top Feature Importances", fontsize=13, fontweight="bold")

        plt.tight_layout()
        output_path = self.output_dir / "model_performance.png"
        plt.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved %s", output_path)
        return output_path

    def generate_all_visualizations(self) -> list[Path]:
        """Generate all charts from real CSV results."""
        outputs = [
            self.create_temporal_analysis(),
            self.create_correlation_analysis(),
            self.create_statistical_overview(),
            self.create_kpi_dashboard(),
        ]
        model_chart = self.create_model_performance()
        if model_chart is not None:
            outputs.append(model_chart)
        return outputs
