"""
Scaling analysis utilities for LLM benchmark results.

Provides functions to analyze and visualize scaling relationships between
model size and performance metrics using power law fits.
"""

import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pandera.typing import DataFrame
from scipy.optimize import curve_fit

from llm_benchmark.analyzer.models import SummaryDataSchema

# Configure logging at module level
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def power_law(x: NDArray[np.float64], a: float, b: float) -> NDArray[np.float64]:
    """Power law function a * x^b with safety for x."""
    x_safe = np.maximum(x, 1e-9)
    return a * (x_safe**b)


def _create_scatter_fit_plot(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    fit_func: Callable[
        [NDArray[np.float64], float, float],
        NDArray[np.float64],
    ],
    initial_guess: Sequence[float],
) -> tuple[float | None, float | None]:
    """
    Create scatter plot with fitted curve and save to file.

    Args:
        df: DataFrame containing data
        x: Column name for x-axis values
        y: Column name for y-axis values
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        output_path: Path to save plot
        fit_func: Function to fit (e.g., power_law)
        initial_guess: Initial parameters for fitting

    Returns:
        Tuple of fitted parameters (a, b) or (None, None) on error

    """
    try:
        plt.figure(figsize=(10, 6))

        # Scatter plot
        plt.scatter(df[x], df[y], label="Data")

        # Fit curve
        popt, _ = curve_fit(fit_func, df[x], df[y], p0=initial_guess)

        # Plot fitted curve
        x_fit = np.linspace(min(df[x]), max(df[x]), 100)
        y_fit = fit_func(x_fit, *popt)
        plt.plot(x_fit, y_fit, "r-", label=f"Fit: y = {popt[0]:.2f} * x^{popt[1]:.2f}")

        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.legend()
        plt.grid(True)
        plt.savefig(output_path)
        plt.close()

        logger.info(f"Plot saved: {output_path}")
        return popt[0], popt[1]

    except Exception as e:
        logger.error(f"Error in _create_scatter_fit_plot: {e}")
        return None, None


def scaling_analysis(
    summary: DataFrame[SummaryDataSchema],
    output_path: Path,
) -> dict[str, dict[str, float | str | dict[str, float]]]:
    """
    Perform scaling analysis for TPS and Latency vs Model Size with power law fits.

    Args:
        summary: DataFrame containing benchmark summary statistics.
            Must conform to SummaryDataSchema from processor.py.
        output_path: Path to save the generated plot

    Returns:
        dict: Dictionary containing analysis results with structure:
            {
                "power_law_fit": {
                    "a": float,  # Power law coefficient for TPS
                    "b": float,  # Power law exponent for TPS
                    "formula": str  # Formula string
                    OR
                    "error": str  # Error message if fit failed
                    OR
                    "message": str  # Info message if analysis skipped
                },
                "latency_power_law_fit": {
                    Same structure as above but for latency
                }
            }

    Raises:
        ValueError: If input DataFrame validation fails

    """
    scaling_analysis_results: dict[str, dict[str, float | str | dict[str, float]]] = {}

    # TPS scaling
    df_scaling = summary.dropna(subset=["model_size_b", "avg_tps"])
    df_scaling = df_scaling[df_scaling["model_size_b"] > 0]

    if len(df_scaling) >= 2:
        logger.info("\n=== Scaling Analysis (TPS vs Model Size) ===")
        initial_guess = [df_scaling["avg_tps"].iloc[0], -1.0]
        a, b = _create_scatter_fit_plot(
            df=df_scaling,
            x="model_size_b",
            y="avg_tps",
            title="Average TPS vs. Model Size",
            xlabel="Model Size (Billion Parameters)",
            ylabel="Average Tokens Per Second (TPS)",
            output_path=output_path / "tps_vs_model_size.png",
            fit_func=power_law,
            initial_guess=initial_guess,
        )

        if a is not None and b is not None:
            logger.info(f"Power Law Fit: TPS ≈ {a:.4f} * ModelSize^{b:.4f}")
            scaling_analysis_results["power_law_fit"] = {
                "a": a,
                "b": b,
                "formula": f"TPS = {a:.4f} * Size^{b:.4f}",
            }
        else:
            logger.warning("Failed to fit power law for TPS vs Model Size")
            scaling_analysis_results["power_law_fit"] = {
                "error": "Failed to fit power law"
            }
    else:
        logger.warning(
            "Skipping TPS scaling analysis: Need >=2 models with valid size and TPS"
        )
        scaling_analysis_results["power_law_fit"] = {
            "message": "Skipped due to insufficient data"
        }

    # Latency scaling
    df_scaling_lat = summary.dropna(subset=["model_size_b", "avg_latency"])
    df_scaling_lat = df_scaling_lat[df_scaling_lat["model_size_b"] > 0]

    if len(df_scaling_lat) >= 2:
        logger.info("\n=== Scaling Analysis (Latency vs Model Size) ===")
        initial_guess_lat = [df_scaling_lat["avg_latency"].iloc[0], 1.0]
        a_lat, b_lat = _create_scatter_fit_plot(
            df=df_scaling_lat,
            x="model_size_b",
            y="avg_latency",
            title="Average Latency vs. Model Size",
            xlabel="Model Size (Billion Parameters)",
            ylabel="Average Latency (seconds)",
            output_path=output_path / "latency_vs_model_size.png",
            fit_func=power_law,
            initial_guess=initial_guess_lat,
        )

        if a_lat is not None and b_lat is not None:
            logger.info(f"Power Law Fit: Latency ≈ {a_lat:.4f} * ModelSize^{b_lat:.4f}")
            scaling_analysis_results["latency_power_law_fit"] = {
                "a": a_lat,
                "b": b_lat,
                "formula": f"Latency = {a_lat:.4f} * Size^{b_lat:.4f}",
            }
        else:
            logger.warning("Failed to fit power law for Latency vs Model Size")
            scaling_analysis_results["latency_power_law_fit"] = {
                "error": "Failed to fit power law"
            }
    else:
        logger.warning("Skipping latency analysis: Need >=2 valid models")
        scaling_analysis_results["latency_power_law_fit"] = {
            "message": "Skipped due to insufficient data"
        }

    return scaling_analysis_results
