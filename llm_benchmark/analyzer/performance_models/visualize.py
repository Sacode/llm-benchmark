"""Visualization utilities for performance model fitting."""

import logging
from itertools import cycle
from pathlib import Path

from matplotlib.figure import SubFigure
from matplotlib.markers import MarkerStyle
from matplotlib.gridspec import SubplotSpec
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from pandera.typing import DataFrame

from llm_benchmark.analyzer.models import (
    FeaturesDataSchema,
    ScalingDataSchema,
    TrainDataSchema,
)
from llm_benchmark.analyzer.performance_models.base import BasePerformanceModel

logger = logging.getLogger(__name__)


def visualize_fit(
    df: DataFrame[TrainDataSchema],
    model: BasePerformanceModel,
    output_file: Path,
) -> None:
    """
    Visualize the fit of a performance model.

    Parameters
    ----------
    df : DataFrame[TrainDataSchema]
        The input data containing features and target values.
    model : BasePerformanceModel
        The performance model used for predictions.
    output_file : Path
        The file path where the visualization will be saved.

    Returns
    -------
    None

    """

    main = plt.figure(figsize=(16, 9), layout="compressed")
    main.suptitle(f"{model.model_name}", wrap=True)

    fig: SubFigure = main.subfigures(1, 1)  # type: ignore[assignment]
    fig.suptitle(f"{model.get_formula()}", fontsize="small", wrap=True)

    # Create a figure with 2 subplots
    axes: list[Axes] = fig.subplots(1, 2, sharex=True)
    axes[0].set_aspect(1)
    axes[1].set_box_aspect(1)  # Equal aspect rati

    # Prepare data for prediction
    x_data = FeaturesDataSchema.validate(df)

    # Make predictions
    y_pred = model.predict(x_data)

    plot_df = df[["model_name", "batch_size", "seq_length", "target"]].copy()
    plot_df["target_pred"] = y_pred
    plot_df["residuals"] = (
        100 * (plot_df["target_pred"] - plot_df["target"]) / plot_df["target"]
    )

    # Group data by unique combinations
    grouped = plot_df.groupby(["model_name", "batch_size", "seq_length"])

    # Create distinct colors and markers
    # Assign a unique color to each model_name
    unique_models = plot_df["model_name"].unique().tolist()
    palette = sns.color_palette("husl", len(unique_models))
    color_map = {model: palette[i] for i, model in enumerate(unique_models)}

    # Assign a unique marker to each (batch_size, seq_length) pair
    batch_marker_size: dict[int, int] = {
        b: i for i, b in enumerate(sorted(plot_df["batch_size"].unique().tolist()))
    }
    unique_seq_lengths: list[int] = sorted(plot_df["seq_length"].unique().tolist())
    markers = cycle(
        [
            "o",
            "s",
            "^",
            "v",
            "<",
            ">",
            "p",
            "*",
            "h",
            "D",
            "d",
            "P",
            "X",
            "1",
            "2",
            "3",
            "4",
            "+",
            "x",
        ]
    )
    seq_length_marker = {s: next(markers) for s in unique_seq_lengths}

    # Plotting loop for each unique combination
    for header, group in grouped:
        model_name, batch_size, context_length = header
        color = color_map[model_name]
        marker = seq_length_marker[context_length]
        marker_size = (5 + batch_marker_size[batch_size]) ** 2

        # Plot Predicted vs Actual
        axes[0].scatter(
            group["target"],
            group["target_pred"],
            alpha=0.7,
            color=color,
            marker=marker,
            s=marker_size,
        )

        # Plot Residuals
        axes[1].scatter(
            group["target"],
            group["residuals"],
            alpha=0.7,
            color=color,
            marker=marker,
            s=marker_size,
        )

    # --- Add common elements back to Plot 1 ---
    max_val_actual = np.max(plot_df["target"]) if len(plot_df["target"]) > 0 else 1
    max_val_pred = y_pred.max() if len(y_pred) > 0 else 1
    max_val = max(max_val_actual, max_val_pred) * 1.1
    axes[0].plot([0, max_val], [0, max_val], "r--", label="_nolegend_")  # Identity line
    axes[0].set_xlabel("Actual TPS")
    axes[0].set_ylabel("Predicted TPS")
    axes[0].set_title("Predicted vs Actual TPS")
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(left=0)
    axes[0].set_ylim(bottom=0)

    # --- Add common elements back to Plot 2 ---
    axes[1].axhline(
        y=0, color="r", linestyle="--", label="_nolegend_"
    )  # Zero residual line
    axes[1].set_xlabel("Actual TPS")
    axes[1].set_ylabel("Residuals (%)")
    axes[1].set_title("Residuals")
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(left=0)

    # Add legend to the first subplot, positioned outside
    # --- Hierarchical legend: model color and (B,N) marker ---
    from matplotlib.lines import Line2D

    # Create figure legend for batch
    batch_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="gray",
            linestyle="None",
            markersize=5 + s,
            label=b,
        )
        for b, s in batch_marker_size.items()
    ]
    fig.legend(
        handles=batch_handles,
        title="Batch size",
        loc="outside right upper",
        fontsize="small",
        title_fontsize="small",
        frameon=True,
    )

    # Create figure legend for seq_length
    seq_length_handles = [
        Line2D(
            [0],
            [0],
            marker=m,
            color="gray",
            linestyle="None",
            label=s,
        )
        for s, m in seq_length_marker.items()
    ]
    fig.legend(
        handles=seq_length_handles,
        title="Batch size",
        loc="outside right lower",
        fontsize="small",
        title_fontsize="small",
        frameon=True,
    )

    # Create figure legend for models
    model_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=color_map[model],
            linestyle="None",
            label=model,
        )
        for model in sorted(unique_models)
    ]
    fig.legend(
        handles=model_handles,
        title="Model",
        loc="outside lower center",
        fontsize="small",
        title_fontsize="small",
        ncols=4,
    )

    main.savefig(output_file)
    plt.close()


def visualize_scaling_results(
    scaling_df: DataFrame[ScalingDataSchema],
    output_dir: Path,
) -> None:
    """
    Generate bar plots for scaling results.

    Creates two types of plots:
    1. Maximum batch size per model for each sequence length
    2. TPS at maximum batch size per model for each sequence length

    Args:
        scaling_df: DataFrame with scaling results
        output_dir: Directory to save plots

    """
    # Bar plot: Maximum batch size per model for each sequence length
    batch_cols = ["b_max_s1024", "b_max_s8192", "b_max_s65536"]
    df_batch = scaling_df.melt(
        id_vars="model_name",
        value_vars=batch_cols,
        var_name="seq_length",
        value_name="max_batch",
    )
    df_batch["seq_length"] = df_batch["seq_length"].str.extract(r"(\d+)$")

    plt.figure(figsize=(12, 6))
    sns.barplot(data=df_batch, x="model_name", y="max_batch", hue="seq_length")
    plt.title("Maximum Batch Size per Model")
    plt.ylabel("Max Batch Size")
    plt.xlabel("Model")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "scaling_max_batch_size.png")
    plt.close()

    # Bar plot: TPS at max batch size per model for each sequence length
    tps_cols = ["b_max_s1024_tps", "b_max_s8192_tps", "b_max_s65536_tps"]
    df_tps = scaling_df.melt(
        id_vars="model_name",
        value_vars=tps_cols,
        var_name="seq_length",
        value_name="tps",
    )
    df_tps["seq_length"] = df_tps["seq_length"].str.extract(r"(\d+)_tps$")

    plt.figure(figsize=(12, 6))
    sns.barplot(data=df_tps, x="model_name", y="tps", hue="seq_length")
    plt.title("TPS at Max Batch Size per Model")
    plt.ylabel("Tokens/sec")
    plt.xlabel("Model")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "scaling_tps_at_max_batch.png")
    plt.close()
