"""
Visualization utilities for benchmark analysis results.

This module provides functions for visualizing model fits and predictions
against actual benchmark data.
"""

import logging
from itertools import cycle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from numpy.typing import NDArray
from pandera.typing import DataFrame
from sklearn.linear_model import LinearRegression

from llm_benchmark.analyzer.models import PreprocessedDataSchema

from .constants import (
    plot_log_linear_fit,
    plot_segmented_exp_model_fit,
    plot_segmented_model_fit,
)

# Assuming these models are defined in .models
# If they are still in analyze_benchmark.py, this import needs adjustment
# For now, importing them as if they are in .models as requested
from .performance_prediction import segmented_experimental_model, segmented_llm_model

# Configure logging at module level
logger = logging.getLogger(__name__)


def visualize_log_linear_model(
    df: DataFrame[PreprocessedDataSchema],
    model: LinearRegression,
    feature_names: list[str],
    is_log: bool = True,
) -> None:
    """
    Visualize the Log-Linear (Power Law) model predictions vs actual data.

    Parameters
    ----------
    df : pandas.DataFrame
        The dataframe containing benchmark data. Must conform to
        PreprocessedDataSchema from processor.py.
    model : sklearn.linear_model
        The trained log-linear model
    feature_names : list
        List of feature names used in the model
    is_log : bool
        Whether the model was trained on log-transformed data

    Raises
    ------
        ValueError: If input DataFrame validation fails

    """
    # Create a figure with 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Prepare data for prediction
    x_data: pd.DataFrame = df[["model_size_b", "batch_size", "output_length"]].copy()
    x_data = x_data.dropna()
    y_actual: NDArray[np.float64] = df.loc[x_data.index, "output_tps"].to_numpy(
        dtype=np.float64
    )  # Convert to numpy array with explicit dtype
    model_details: pd.DataFrame = df.loc[
        x_data.index, ["model_name", "batch_size", "output_length"]
    ]

    # Make predictions
    if is_log:
        x_log: NDArray[np.float64] = np.log1p(x_data)
        y_log_pred: NDArray[np.float64] = model.predict(x_log)
        y_pred: NDArray[np.float64] = np.expm1(y_log_pred)
    else:
        y_pred = model.predict(x_data)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_pred[y_pred < 0] = 0  # Ensure non-negative predictions

    residuals: NDArray[np.float64] = y_actual - y_pred

    # Combine data for easier plotting
    plot_df: pd.DataFrame = model_details.copy()
    plot_df["y_actual"] = y_actual
    plot_df["y_pred"] = y_pred
    plot_df["residuals"] = residuals

    # Group data by unique combinations
    grouped = plot_df.groupby(["model_name", "batch_size", "output_length"])

    # Create distinct colors and markers
    unique_groups = (
        plot_df[["model_name", "batch_size", "output_length"]]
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
            group["y_actual"],
            group["y_pred"],
            alpha=0.7,
            color=color,
            marker=marker,
            label=label,
        )

        # Plot Residuals
        axes[1].scatter(
            group["y_pred"],
            group["residuals"],
            alpha=0.7,
            color=color,
            marker=marker,
            label=label,
        )

    # --- Add common elements back to Plot 1 ---
    max_val_actual = y_actual.max() if len(y_actual) > 0 else 1
    max_val_pred = y_pred.max() if len(y_pred) > 0 else 1
    max_val = max(max_val_actual, max_val_pred) * 1.1
    axes[0].plot([0, max_val], [0, max_val], "r--", label="_nolegend_")  # Identity line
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
    formula = f"TPS ≈ {np.expm1(model.intercept_):.4f}"
    for feature_name, coef in zip(feature_names, model.coef_, strict=True):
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
    plt.savefig(plot_log_linear_fit())
    plt.close()


def visualize_segmented_model(
    df: DataFrame[PreprocessedDataSchema],
    params: list[float],
) -> None:
    """
    Visualize the Segmented Physical Model predictions vs actual data.

    Parameters
    ----------
    df : pandas.DataFrame
        The dataframe containing benchmark data. Must conform to
        PreprocessedDataSchema from processor.py.
    params : array-like
        The parameters of the segmented model [C, a, b, alpha, B_max, beta, threshold]
    param_names : list
        List of parameter names

    Raises
    ------
        ValueError: If input DataFrame validation fails

    """
    # Create a figure with 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Prepare data for prediction
    df_model = df.dropna(
        subset=["model_size_b", "batch_size", "context_length", "output_tps"]
    )
    x_data = df_model[["model_size_b", "batch_size", "context_length"]].values
    y_actual: NDArray[np.float64] = df_model["output_tps"].to_numpy(dtype=np.float64)

    # Make predictions
    y_pred = segmented_llm_model(params, x_data)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_pred[y_pred < 0] = 0  # Ensure non-negative predictions

    residuals: NDArray[np.float64] = y_actual - y_pred

    # Combine data for easier plotting
    plot_df = df_model[["model_name", "batch_size", "context_length"]].copy()
    plot_df["y_actual"] = y_actual
    plot_df["y_pred"] = y_pred
    plot_df["residuals"] = residuals

    # Group data by unique combinations
    grouped = plot_df.groupby(["model_name", "batch_size", "context_length"])

    # Create distinct colors and markers
    unique_groups = (
        plot_df[["model_name", "batch_size", "context_length"]]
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
            group["y_actual"],
            group["y_pred"],
            alpha=0.7,
            color=color,
            marker=marker,
            label=label,
        )

        # Plot Residuals
        axes[1].scatter(
            group["y_pred"],
            group["residuals"],
            alpha=0.7,
            color=color,
            marker=marker,
            label=label,
        )

    # --- Add common elements back to Plot 1 ---
    max_val_actual = np.max(y_actual) if len(y_actual) > 0 else 1
    max_val_pred = y_pred.max() if len(y_pred) > 0 else 1
    max_val = max(max_val_actual, max_val_pred) * 1.1
    axes[0].plot([0, max_val], [0, max_val], "r--", label="_nolegend_")  # Identity line
    axes[0].set_xlabel("Actual Output TPS")
    axes[0].set_ylabel("Predicted Output TPS")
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
    c_param, a, b, alpha, b_max, beta, threshold = params
    formula = (
        f"TPS ≈ {c_param:.4f} * "
        f"(P^{a:.4f} * N^{b:.4f})^(-1) * "
        f"min(B^{alpha:.4f}, {b_max:.1f}^{alpha:.4f}) * "
        f"(1 - {beta:.4f}*max(0, P*N*B - {threshold:.1f})/{threshold:.1f})"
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
    plt.savefig(plot_segmented_model_fit())
    plt.close()


def visualize_segmented_experimental_model(
    df: DataFrame[PreprocessedDataSchema],
    params: list[float],
    param_names: list[str],
) -> None:
    """
    Visualize the Segmented Experimental Model predictions vs actual data.

    Parameters
    ----------
    df : pandas.DataFrame
        The dataframe containing benchmark data. Must conform to
        PreprocessedDataSchema from processor.py.
    params : array-like
        The parameters of the segmented experimental model:
        [C, a, b, alpha, K_bmax, d, e, beta, threshold]
    param_names : list
        List of parameter names

    Raises
    ------
        ValueError: If input DataFrame validation fails

    """
    # Create a figure with 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Prepare data for prediction
    df_model = df.dropna(
        subset=["model_size_b", "batch_size", "context_length", "output_tps"]
    )
    x_data = df_model[["model_size_b", "batch_size", "context_length"]].values
    y_actual: NDArray[np.float64] = df_model["output_tps"].to_numpy(dtype=np.float64)

    # Make predictions
    y_pred = segmented_experimental_model(params, x_data)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_pred[y_pred < 0] = 0  # Ensure non-negative predictions

    residuals: NDArray[np.float64] = y_actual - y_pred

    # Combine data for easier plotting
    plot_df = df_model[["model_name", "batch_size", "context_length"]].copy()
    plot_df["y_actual"] = y_actual
    plot_df["y_pred"] = y_pred
    plot_df["residuals"] = residuals

    # Group data by unique combinations
    grouped = plot_df.groupby(["model_name", "batch_size", "context_length"])

    # Create distinct colors and markers
    unique_groups = (
        plot_df[["model_name", "batch_size", "context_length"]]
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
            group["y_actual"],
            group["y_pred"],
            alpha=0.7,
            color=color,
            marker=marker,
            label=label,
        )

        # Plot Residuals
        axes[1].scatter(
            group["y_pred"],
            group["residuals"],
            alpha=0.7,
            color=color,
            marker=marker,
            label=label,
        )

    # --- Add common elements back to Plot 1 ---
    max_val_actual = np.max(y_actual) if len(y_actual) > 0 else 1
    max_val_pred = y_pred.max() if len(y_pred) > 0 else 1
    max_val = max(max_val_actual, max_val_pred) * 1.1
    axes[0].plot([0, max_val], [0, max_val], "r--", label="_nolegend_")  # Identity line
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
    params_dict = dict(zip(param_names, params, strict=False))
    c_param: float = params_dict["C"]
    a: float = params_dict["a"]
    b: float = params_dict["b"]
    alpha: float = params_dict["alpha"]
    k_bmax: float = params_dict["K_bmax"]
    d: float = params_dict["d"]
    try:
        e: float = params_dict["e"]
    except KeyError:
        e = 0.0
    beta: float = params_dict["beta"]
    threshold: float = params_dict["threshold"]

    bmax_formula = f"{k_bmax:.4f} / (P^{d:.4f} * N^{e:.4f})"
    formula = (
        f"TPS ≈ {c_param:.4f} * "
        f"(P^{a:.4f} * N^{b:.4f})^(-1) * "
        f"min(B^{alpha:.4f}, ({bmax_formula})^{alpha:.4f}) * "
        f"(1 - {beta:.4f}*max(0, P*N*B - {threshold:.1f})/{threshold:.1f})"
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
    plt.savefig(plot_segmented_exp_model_fit())
    plt.close()
