import logging
from abc import abstractmethod
from itertools import cycle
from pathlib import Path
from typing import Any, Generic, Self, TypeVar

import numpy as np
import optype.numpy as onp
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from numpy.typing import NDArray
from pandera.typing import DataFrame
from pydantic import BaseModel
from scipy.optimize import minimize
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from llm_benchmark.analyzer.models import (
    FeaturesDataSchema,
    TrainDataSchema,
)

from .base import BasePerformanceModel, TrainingResults

logger = logging.getLogger(__name__)


class BaseModelParams(BaseModel):

    def to_ndarray(self) -> onp.Array1D[np.float64]:
        """
        Convert the model parameters parameters to a list of floats.

        Returns
        -------
        onp.Array1D[np.float64]
            A list containing the model state parameters in the order:
            [c, a, b, alpha, b_max, penalty_factor, threshold].

        """
        dump = self.model_dump()
        values = list(dump.values())
        array = np.array(values, dtype=np.float64)

        return array  # type: ignore

    @classmethod
    def from_ndarray(cls, params: onp.Array1D[np.float64]) -> Self:
        """
        Create a SegmentedModelParams instance from a NumPy array.

        Parameters
        ----------
        params : onp.Array1D[np.float64]
            A one-dimensional NumPy array containing the model parameters.

        Returns
        -------
        SegmentedModelParams
            An instance of SegmentedModelParams initialized with the given parameters.

        """
        kwargs = dict(zip(cls.model_fields.keys(), params, strict=True))
        return cls(**kwargs)


ParamsT = TypeVar("ParamsT", bound=BaseModelParams)


class BaseSegmentedModel(Generic[ParamsT], BasePerformanceModel):
    """Base class for segmented models."""

    def __init__(
        self,
        params_type: type[ParamsT],
        model_slug: str,
        model_name: str,
        params: ParamsT | None = None,
    ) -> None:
        """Initialize with features and targets."""
        super().__init__(model_slug, model_name)
        self.params = params
        self.params_type = params_type

    @abstractmethod
    def _train(
        self, x: DataFrame[FeaturesDataSchema], y: onp.Array1D[np.float64]
    ) -> ParamsT:
        """Train the log-linear regression model."""
        pass

    def _get_extra(self) -> dict[str, object]:
        return {}

    def train(self, df: DataFrame[TrainDataSchema]) -> TrainingResults:
        """Train the log-linear regression model."""
        x = FeaturesDataSchema.validate(df)
        y = df["target"].to_numpy()

        self.params = self._train(x, y)

        y_pred = self.predict(x)
        r2 = r2_score(y, y_pred)
        mae = mean_absolute_error(y, y_pred)

        return TrainingResults(
            r2=r2,
            mae=mae,
            params=self.params.model_dump(),
            extra=self._get_extra(),
        )

    def loss(
        self,
        params: onp.Array1D[np.float64],
        x: DataFrame[FeaturesDataSchema],
        y: onp.Array1D[np.float64],
    ) -> float:
        """Calculate loss between true and predicted values."""
        self.params = self.params_type.from_ndarray(params)
        y_pred = self.predict(x)
        loss = mean_squared_error(y, y_pred)
        return float(loss)


class SegmentedModelParams(BaseModelParams):
    """
    Represents the parameters of the segmented model.

    Attributes
    ----------
    c : float
        base performance constant.
    a : float
        model size exponent (typically ~1).
    b : float
        Exponent for the output length.
    alpha : float
        batch efficiency exponent (typically <1).
    b_max : float
        batch size at which saturation occurs.
    penalty_factor : float
        Factor for penalizing overload.
    threshold : float
        P*N*B threshold where memory limitations start.

    """

    c: float
    a: float
    b: float
    alpha: float
    b_max: float
    penalty_factor: float
    threshold: float


class SegmentedModel(BaseSegmentedModel[SegmentedModelParams]):
    """
    Physically-based segmented model for LLM inference performance.

    Parameters
    ----------
        params: Model parameters [C, a, b, alpha, B_max, beta, threshold]

    """

    def __init__(self, params: SegmentedModelParams | None = None) -> None:
        """Initialize with features and targets."""
        super().__init__(
            SegmentedModelParams,
            "segmented",
            "Physically-based segmented",
            params,
        )

    def _train(
        self, x: DataFrame[FeaturesDataSchema], y: onp.Array1D[np.float64]
    ) -> SegmentedModelParams:
        # Initial parameter guesses
        mean_p = x["model_size_b"].mean()
        max_p = x["model_size_b"].max()
        max_b = x["batch_size"].max()
        mean_n = x["seq_length"].mean()
        max_n = x["seq_length"].max()
        mean_tps = y.mean()

        initial_params = SegmentedModelParams(
            c=mean_tps,
            a=1.0,
            b=0.1,
            alpha=0.5,
            b_max=max_b,
            penalty_factor=0.5,
            threshold=mean_p * mean_n * max_b,
        )

        # Parameter bounds
        bounds_exp = [
            (0.1, mean_tps * 10),  # C: positive, reasonable range
            (0.1, 2.0),  # a: positive, reasonable range
            (0.01, 1.0),  # b: small positive value
            (0.1, 1.0),  # alpha: between 0 and 1
            (1.0, max_b * 2),  # B_max: positive, reasonable range
            (0.0, 1.0),  # beta (penalty_factor): between 0 and 1
            (
                1.0,
                max_p * max_n * max_b * 2,
            ),  # threshold
        ]

        # Optimize model parameters
        result_exp = minimize(  # type: ignore
            self.loss,
            x0=initial_params.to_ndarray(),
            args=(x, y),
            bounds=bounds_exp,
            method="l-bfgs-b",
        )

        # Get optimized parameters
        params = SegmentedModelParams.from_ndarray(result_exp.x)

        return params

    def predict(self, df: DataFrame[FeaturesDataSchema]) -> onp.Array1D[np.float64]:
        """Predict performance for given input features."""
        if self.params is None:
            raise ValueError("Model parameters are not set. Train the model first.")

        param_count, batch_size, seq_length = (
            df["model_size_b"].to_numpy(),
            df["batch_size"].to_numpy(),
            df["seq_length"].to_numpy(),
        )

        # Computational component (inverse of P^a * N^b)
        p_a = param_count**self.params.a
        n_b = seq_length**self.params.b
        comp_factor = (p_a * n_b) ** (-1)

        # Batch parallelism with saturation
        batch_factor = np.minimum(
            batch_size**self.params.alpha, self.params.b_max**self.params.alpha
        )

        # Represents the relative amount by which the load exceeds the threshold
        overload_factor = (
            np.maximum(0, param_count * seq_length * batch_size - self.params.threshold)
            / self.params.threshold
        )

        # Memory/bandwidth limitation factor
        mem_factor = 1.0 - self.params.penalty_factor * overload_factor

        # Prevent negative or zero values
        mem_factor = np.maximum(0.01, mem_factor)

        # Combined model
        tps = self.params.c * comp_factor * batch_factor * mem_factor

        return tps  # type: ignore

    def visualize(
        self,
        df: DataFrame[TrainDataSchema],
        output_file: Path,
    ) -> None:
        """
        Visualize the model's predictions and residuals.

        Parameters
        ----------
        df : DataFrame[TrainDataSchema]
            The training data containing features and target values.
        output_file : Path
            The file path where the visualization will be saved.

        Raises
        ------
        ValueError
            If the model parameters are not set before calling this method.

        """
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

        # Clear existing axes content if any
        axes[0].clear()
        axes[1].clear()

        # Plotting loop for each unique combination
        for i, (name, group) in enumerate(grouped):
            model_name, batch_size, seq_length = name
            label = f"{model_name} (B={batch_size}, N={seq_length})"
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
        axes[0].set_xlabel("Actual TPS")
        axes[0].set_ylabel("Predicted TPS")
        axes[0].set_title("Segmented Physical Model: Predicted vs Actual TPS")
        axes[0].grid(True, alpha=0.3)
        axes[0].set_xlim(left=0)
        axes[0].set_ylim(bottom=0)

        # --- Add common elements back to Plot 2 ---
        axes[1].axhline(
            y=0, color="r", linestyle="--", label="_nolegend_"
        )  # Zero residual line
        axes[1].set_xlabel("Predicted TPS")
        axes[1].set_ylabel("Residuals (Actual - Predicted)")
        axes[1].set_title("Segmented Physical Model: Residuals")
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
        formula = (
            f"TPS ≈ {self.params.c:.4f} * "
            f"(P^{self.params.a:.4f} * N^{self.params.b:.4f})^(-1) * "
            f"min(B^{self.params.alpha:.4f}, {self.params.b_max:.1f}^{self.params.alpha:.4f}) * "
            f"(1 - {self.params.penalty_factor:.4f}*max(0, P*N*B - {self.params.threshold:.1f})/{self.params.threshold:.1f})"
        )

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


class SegmentedExperimentalModelParams(BaseModelParams):
    c: float
    a: float
    b: float
    alpha: float
    k_bmax: float
    d: float
    e: float
    penalty_factor: float
    threshold: float


class SegmentedExperimentalModel(BaseSegmentedModel[SegmentedExperimentalModelParams]):
    """Experimental segmented model where B_max depends on P and N."""

    def __init__(self, params: SegmentedExperimentalModelParams | None = None) -> None:
        """Initialize with features and targets."""
        super().__init__(
            SegmentedExperimentalModelParams,
            "segmented_experimental",
            "Physically-based Experimental",
            params,
        )

    def _train(
        self, x: DataFrame[FeaturesDataSchema], y: NDArray[np.float64]
    ) -> SegmentedExperimentalModelParams:
        mean_p = x["model_size_b"].mean()
        max_p = x["model_size_b"].max()
        max_b = x["batch_size"].max()
        mean_n = x["seq_length"].mean()
        max_n = x["seq_length"].max()
        mean_tps = y.mean()

        # Initial guesses for d and e
        initial_d = 0.5
        initial_e = 0.1
        # Guess K_bmax based on max_B and mean P, N with initial d, e
        initial_k_bmax = max_b * (mean_p**initial_d) * (mean_n**initial_e)

        initial_params_exp = SegmentedExperimentalModelParams(
            c=mean_tps,  # C
            a=1.0,  # a
            b=0.1,  # b
            alpha=0.5,  # alpha
            k_bmax=initial_k_bmax,  # K_bmax
            d=initial_d,  # d
            e=initial_e,  # e
            penalty_factor=0.5,  # beta (penalty_factor)
            threshold=mean_p * mean_n * max_b,  # threshold
        )

        # Parameter bounds
        bounds_exp = [
            (0.1, mean_tps * 10),  # C
            (0.1, 2.0),  # a
            (0.01, 1.0),  # b
            (0.1, 1.0),  # alpha
            (1.0, initial_k_bmax * 10),  # K_bmax (positive, tighter range)
            (0.01, 1.0),  # d (positive, tighter range)
            (0.01, 1.0),  # e (positive)
            (0.0, 1.0),  # beta
            (
                1.0,
                max_p * max_n * max_b * 2,
            ),  # threshold
        ]

        # Optimize model parameters
        result_exp = minimize(  # type: ignore
            self.loss,
            initial_params_exp.to_ndarray(),
            args=(x, y),
            bounds=bounds_exp,
            method="l-bfgs-b",
        )

        params = SegmentedExperimentalModelParams.from_ndarray(result_exp.x)

        return params

    def calc_batch_scaling(self, model_size_b: int, seq_length: int) -> float:
        if self.params is None:
            raise ValueError("Model parameters are not set. Train the model first.")

        b_max: float = self.params.k_bmax / (
            model_size_b**self.params.d * seq_length**self.params.e
        )

        return b_max

    def predict(self, df: DataFrame[FeaturesDataSchema]) -> onp.Array1D[np.float64]:
        """Predict performance for given input features."""
        if self.params is None:
            raise ValueError("Model parameters are not set. Train the model first.")

        param_count, batch_size, seq_length = (
            df["model_size_b"].to_numpy(),
            df["batch_size"].to_numpy(),
            df["seq_length"].to_numpy(),
        )
        """Predict performance based on input features."""

        # Computational component
        comp_factor = (param_count**self.params.a * seq_length**self.params.b) ** (-1)

        # Calculate B_max dependent on P and N
        b_max_val = self.params.k_bmax / (
            param_count**self.params.d * seq_length**self.params.e
        )
        # Ensure B_max_val is at least 1
        b_max_val = np.maximum(b_max_val, 1.0)

        # Batch parallelism with saturation dependent on P and N
        batch_factor = np.minimum(
            batch_size**self.params.alpha, b_max_val**self.params.alpha
        )

        # Overload factor
        overload_factor = (
            np.maximum(0, param_count * seq_length * batch_size - self.params.threshold)
            / self.params.threshold
        )

        # Memory/bandwidth limitation factor
        mem_factor = 1.0 - self.params.penalty_factor * overload_factor
        mem_factor = np.maximum(0.01, mem_factor)  # Prevent negative TPS

        # Combined model
        tps = self.params.c * comp_factor * batch_factor * mem_factor

        return tps  # type: ignore

    def visualize(
        self,
        df: DataFrame[TrainDataSchema],
        output_file: Path,
    ) -> None:
        """
        Visualize the model's predictions and residuals.

        Parameters
        ----------
        df : DataFrame[TrainDataSchema]
            The training data containing features and target values.
        output_file : Path
            The file path where the visualization will be saved.

        Raises
        ------
        ValueError
            If the model parameters are not set before calling this method.

        """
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

        # Clear existing axes content if any
        axes[0].clear()
        axes[1].clear()

        # Plotting loop for each unique combination
        for i, (name, group) in enumerate(grouped):
            model_name, batch_size, context_length = name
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
        axes[0].set_xlabel("Actual TPS")
        axes[0].set_ylabel("Predicted TPS")
        axes[0].set_title("Segmented Experimental Model: Predicted vs Actual TPS")
        axes[0].grid(True, alpha=0.3)
        axes[0].set_xlim(left=0)
        axes[0].set_ylim(bottom=0)

        # --- Add common elements back to Plot 2 ---
        axes[1].axhline(
            y=0, color="r", linestyle="--", label="_nolegend_"
        )  # Zero residual line
        axes[1].set_xlabel("Predicted TPS")
        axes[1].set_ylabel("Residuals (Actual - Predicted)")
        axes[1].set_title("Segmented Experimental Model: Residuals")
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
        bmax_formula = f"{self.params.k_bmax:.4f} / (P^{self.params.d:.4f} * N^{self.params.e:.4f})"
        formula = (
            f"TPS ≈ {self.params.c:.4f} * "
            f"(P^{self.params.a:.4f} * N^{self.params.b:.4f})^(-1) * "
            f"min(B^{self.params.alpha:.4f}, ({bmax_formula})^{self.params.alpha:.4f}) * "
            f"(1 - {self.params.penalty_factor:.4f}*max(0, P*N*B - {self.params.threshold:.1f})/{self.params.threshold:.1f})"
        )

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
