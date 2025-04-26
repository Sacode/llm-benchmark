"""Plotting utilities for benchmark results visualization."""

import logging
import os
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from pandera.typing import DataFrame

from llm_benchmark.analyzer.models import PreprocessedDataSchema

# Configure logging at module level
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def plot_tps_vs_batch(df: DataFrame[PreprocessedDataSchema], results_dir: Path) -> None:
    """
    Generate and save TPS vs Batch Size plot.

    Args:
        df: DataFrame containing benchmark results. Must conform to
            PreprocessedDataSchema from processor.py.
        results_dir: Optional path to directory for saving plot

    Raises:
        ValueError: If input DataFrame validation fails

    """
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x="batch_size", y="output_tps", hue="model_name", marker="o")
    plt.title("Tokens Per Second (TPS) vs. Batch Size")
    plt.xlabel("Batch Size")
    plt.ylabel("Tokens Per Second (TPS)")
    plt.legend(title="Model", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout(rect=(0, 0, 0.85, 1))
    plot_path = os.path.join(results_dir or ".", "tps_vs_batch_size.png")
    plt.savefig(plot_path)
    plt.close()
    logger.info(f"Plot saved: {plot_path}")


def plot_latency_vs_batch(
    df: DataFrame[PreprocessedDataSchema], results_dir: Path
) -> None:
    """
    Generate and save Latency vs Batch Size plot.

    Args:
        df: DataFrame containing benchmark results. Must conform to
            PreprocessedDataSchema from processor.py.
        results_dir: Optional path to directory for saving plot

    Raises:
        ValueError: If input DataFrame validation fails

    """
    plt.figure(figsize=(10, 6))
    sns.lineplot(
        data=df, x="batch_size", y="total_duration", hue="model_name", marker="o"
    )
    plt.title("Total Latency vs. Batch Size")
    plt.xlabel("Batch Size")
    plt.ylabel("Latency (seconds)")
    plt.legend(title="Model", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout(rect=(0, 0, 0.85, 1))
    plot_path = os.path.join(results_dir or ".", "latency_vs_batch_size.png")
    plt.savefig(plot_path)
    plt.close()
    logger.info(f"Plot saved: {plot_path}")
