from abc import abstractmethod
from itertools import cycle
from pathlib import Path

import numpy as np
import optype.numpy as onp
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from numpy.typing import NDArray
from pandera.typing import DataFrame
from pydantic import BaseModel
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_log_error,
)

from llm_benchmark.analyzer.models import (
    FeaturesDataSchema,
    TrainDataSchema,
)
from llm_benchmark.analyzer.performance_models.base import (
    BasePerformanceModel,
    TrainingResults,
)


class LinearModelParams(BaseModel):
    intercept: float
    coefficients: dict[str, float]

    @classmethod
    def create_from_model(
        cls, model: LinearRegression, feature_names: list[str]
    ) -> "LinearModelParams":
        """Create state from a trained model."""
        return cls(
            intercept=float(model.intercept_),
            coefficients={
                name: float(coef)
                for name, coef in zip(feature_names, model.coef_, strict=True)
            },
        )

    def set_model_state(
        self, model: LinearRegression, feature_names: list[str]
    ) -> None:
        """Set the model state from a trained model."""
        self.intercept = float(model.intercept_)
        self.coefficients = {
            name: float(coef)
            for name, coef in zip(feature_names, model.coef_, strict=True)
        }


class BaseLinearModel(BasePerformanceModel):
    """Base class for log-linear regression models."""

    def __init__(
        self,
        model_slug: str,
        model_name: str,
        feature_names: list[str],
        params: LinearModelParams | None = None,
    ) -> None:
        """Initialize with features and targets."""
        super().__init__(model_slug, model_name)
        self.feature_names = feature_names
        self.params = params
        self.model = LinearRegression()
        if params:
            params.set_model_state(self.model, self.feature_names)

    @abstractmethod
    def get_x(self, df: DataFrame[FeaturesDataSchema]) -> NDArray[np.float64]:
        """Get the feature matrix from the dataframe."""
        pass

    def get_y(self, df: DataFrame[TrainDataSchema]) -> onp.Array1D[np.float64]:
        """Get the target variable from the dataframe."""
        return df["target"].to_numpy()

    @abstractmethod
    def _train(self, x: NDArray[np.float64], y: onp.Array1D[np.float64]) -> None:
        """Train the log-linear regression model."""
        pass

    @abstractmethod
    def _predict(self, x: NDArray[np.float64]) -> onp.Array1D[np.float64]:
        """Predict using the trained log-linear regression model."""
        pass

    def train(self, df: DataFrame[TrainDataSchema]) -> TrainingResults:
        """Train the log-linear regression model."""
        x = self.get_x(FeaturesDataSchema.validate(df))
        y = self.get_y(df)

        self._train(x, y)
        self.params = LinearModelParams.create_from_model(
            self.model, self.feature_names
        )

        y_pred = self._predict(x)

        return TrainingResults(
            r2=r2_score(y, y_pred),
            r2_log=r2_score(np.log1p(y), np.log1p(y_pred)),
            mae=mean_absolute_error(y, y_pred),
            mape=mean_absolute_percentage_error(y, y_pred),
            rmsle=root_mean_squared_log_error(y, y_pred),
            params=self.params.model_dump(),
            extra={
                "is_log": True,
            },
        )

    def predict(self, df: DataFrame[FeaturesDataSchema]) -> onp.Array1D[np.float64]:
        """Predict using the trained log-linear regression model."""
        x = self.get_x(df)
        y_pred = self._predict(x)
        return y_pred

    def get_formula(self) -> str:
        if self.params is None:
            raise ValueError("Model parameters are not set. Train the model first.")

        formula = f"TPS ≈ {np.expm1(self.params.intercept):.4f}"
        for feature_name, coef in self.params.coefficients.items():
            if coef >= 0:
                formula += f" * {feature_name}^{coef:.4f}"
            else:
                formula += f" / {feature_name}^{abs(coef):.4f}"

        return formula

    def visualize(self, df: DataFrame[TrainDataSchema], output_file: Path) -> None:
        """Visualize the log-linear model results."""
        if self.params is None:
            raise ValueError("Model parameters are not set. Train the model first.")

        # Create a figure with 2 subplots
        axes: list[Axes]
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))

        # Prepare data for prediction
        x_data = FeaturesDataSchema.validate(df)

        # Make predictions
        y_pred = self.predict(x_data)

        plot_df = df[["model_name", "batch_size", "seq_length", "target"]].copy()
        plot_df["target_pred"] = y_pred
        plot_df["residuals"] = plot_df["target"] - plot_df["target_pred"]

        # Group data by unique combinations
        grouped = plot_df.groupby(["model_name", "batch_size", "seq_length"])

        # Create distinct colors and markers
        unique_groups = (
            plot_df[["model_name", "batch_size", "seq_length"]]
            .drop_duplicates()
            .values.tolist()
        )
        n_groups = len(unique_groups)
        palette = sns.color_palette("husl", n_groups)
        markers = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h", "+", "x"]
        marker_cycler = cycle(markers)

        # Clear existing axes content if any (e.g., from previous legend)
        axes[0].clear()
        axes[1].clear()

        # Plotting loop for each unique combination
        for i, (group_header, group) in enumerate(grouped):
            model_name, batch_size, context_length = group_header
            label = f"{model_name} (B={batch_size}, N={context_length})"
            color = palette[i % len(palette)]
            marker = next(marker_cycler)

            # Plot Predicted vs Actual
            axes[0].scatter(
                group["target"],
                group["target_pred"],
                alpha=0.7,
                color=color,
                marker=marker,
                label=label,
            )

            # Plot Residuals
            axes[1].scatter(
                group["target_pred"],
                group["residuals"],
                alpha=0.7,
                color=color,
                marker=marker,
                label=label,
            )

        # --- Add common elements back to Plot 1 ---
        max_val_actual = np.max(plot_df["target"]) if len(plot_df["target"]) > 0 else 1
        max_val_pred = y_pred.max() if len(y_pred) > 0 else 1
        max_val = max(max_val_actual, max_val_pred) * 1.1
        axes[0].plot(
            [0, max_val], [0, max_val], "r--", label="_nolegend_"
        )  # Identity line
        axes[0].set_xlabel("Actual Output TPS")
        axes[0].set_ylabel("Predicted Output TPS")
        axes[0].set_title("Log-Linear Model: Predicted vs Actual TPS")
        axes[0].grid(True, alpha=0.3)
        axes[0].set_xlim(left=0)
        axes[0].set_ylim(bottom=0)

        # --- Add common elements back to Plot 2 ---
        axes[1].axhline(
            y=0, color="r", linestyle="--", label="_nolegend_"
        )  # Zero residual line
        axes[1].set_xlabel("Predicted TPS")
        axes[1].set_ylabel("Residuals (Actual - Predicted)")
        axes[1].set_title("Log-Linear Model: Residuals")
        axes[1].grid(True, alpha=0.3)
        axes[1].set_xlim(left=0)

        # Add legend to the first subplot, positioned outside
        axes[0].legend(
            title="Model (B=Batch Size, N=Context Length)",
            # Position slightly outside top-right
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            fontsize="x-small",  # Smaller font for potentially long legend
            ncol=1,
        )  # Single column legend

        # Add model formula as text
        formula = f"TPS ≈ {np.expm1(self.params.intercept):.4f}"
        for feature_name, coef in self.params.coefficients.items():
            if coef >= 0:
                formula += f" * {feature_name}^{coef:.4f}"
            else:
                formula += f" / {feature_name}^{abs(coef):.4f}"

        plt.figtext(
            0.45,
            0.01,
            f"Model: {formula}",
            ha="center",
            fontsize=9,
            wrap=True,
            bbox={"facecolor": "lightgray", "alpha": 0.5, "pad": 3},
        )

        # Adjust layout to prevent legend overlap and make space for formula
        # Leave space on right and bottom
        plt.tight_layout(rect=(0, 0.05, 0.80, 0.95))
        plt.savefig(output_file)
        plt.close()


class LogLinearModel(BaseLinearModel):
    """Log-linear regression model for performance prediction."""

    def __init__(
        self,
        params: LinearModelParams | None = None,
    ) -> None:
        """Initialize with features, targets, and feature names."""
        super().__init__(
            "log_linear",
            "Log-linear regression",
            feature_names=["P", "B", "N"],
            params=params,
        )

    def get_x(self, df: DataFrame[FeaturesDataSchema]) -> NDArray[np.float64]:
        """Get the feature matrix from the dataframe."""
        return df[["model_size_b", "batch_size", "seq_length"]].to_numpy()

    def _train(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> None:
        """Train the log-linear regression model."""
        x_log = np.log1p(x)
        y_log = np.log1p(y)

        self.model.fit(x_log, y_log)

    def _predict(self, x: NDArray[np.float64]) -> onp.Array1D[np.float64]:
        """Predict using the trained log-linear regression model."""
        x_log = np.log1p(x)
        y_log_pred = self.model.predict(x_log)
        y_pred = np.expm1(y_log_pred).astype(np.float64)
        y_pred[y_pred < 0] = 0
        return y_pred  # type: ignore


class SimplifiedLogLinearModel(BaseLinearModel):
    """Simplified log-linear model using selected features."""

    def __init__(
        self,
        params: LinearModelParams | None = None,
    ) -> None:
        """Initialize with features and targets."""
        super().__init__(
            "log_linear_simplified",
            "Simplified log-linear",
            feature_names=["P", "B"],
            params=params,
        )

    def get_x(self, df: DataFrame[FeaturesDataSchema]) -> NDArray[np.float64]:
        """Get the feature matrix from the dataframe."""
        return df[["model_size_b", "batch_size"]].to_numpy()

    def _train(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> None:
        """Train the simplified log-linear model."""
        x_log = np.log1p(x)
        y_log = np.log1p(y)

        self.model.fit(x_log, y_log)

    def _predict(self, x: NDArray[np.float64]) -> onp.Array1D[np.float64]:
        x_log = np.log1p(x)
        y_log_pred = self.model.predict(x_log)
        y_pred = np.expm1(y_log_pred).astype(np.float64)
        y_pred[y_pred < 0] = 0
        return y_pred  # type: ignore
