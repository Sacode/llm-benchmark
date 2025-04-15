"""Path constants for benchmark analysis results and visualizations."""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
"""Base directory path where the analyzer module is located."""

DEFAULT_RESULTS_DIR = os.path.join(BASE_DIR, "..", "results")
"""Default directory path where benchmark results and analysis files are stored."""

def get_results_dir(override: str | None = None) -> str:
    """
    Get the results directory path.
    
    Args:
        override: Optional path to override the default results directory.
    
    Returns:
        The override path if provided and not empty, otherwise DEFAULT_RESULTS_DIR.

    """
    return override if override else DEFAULT_RESULTS_DIR

def results_path(filename: str, base_dir: str | None = None) -> str:
    """
    Generate a full path for a results file.
    
    Args:
        filename: Name of the results file.
        base_dir: Optional base directory to override the default results directory.
    
    Returns:
        Full path to the results file.

    """
    base = get_results_dir(base_dir)
    return os.path.join(base, filename)

def default_results_json(base_dir: str | None = None) -> str:
    """Get path for raw benchmark results in JSON format."""
    return results_path("benchmark_results.json", base_dir)

def summary_csv(base_dir: str | None = None) -> str:
    """Get path for benchmark summary statistics in CSV format."""
    return results_path("benchmark_summary.csv", base_dir)

def analysis_json(base_dir: str | None = None) -> str:
    """Get path for storing analysis results in JSON format."""
    return results_path("analysis_results.json", base_dir)

def plot_tps(base_dir: str | None = None) -> str:
    """Get path for tokens-per-second vs batch size visualization."""
    return results_path("tps_vs_batch_size.png", base_dir)

def plot_lat(base_dir: str | None = None) -> str:
    """Get path for latency vs batch size visualization."""
    return results_path("latency_vs_batch_size.png", base_dir)

def plot_tps_model(base_dir: str | None = None) -> str:
    """Get path for tokens-per-second vs model size visualization."""
    return results_path("tps_vs_model_size.png", base_dir)

def plot_log_linear_fit(base_dir: str | None = None) -> str:
    """Get path for log-linear model fit visualization."""
    return results_path("log_linear_fit.png", base_dir)

def plot_segmented_model_fit(base_dir: str | None = None) -> str:
    """Get path for segmented model fit visualization."""
    return results_path("segmented_model_fit.png", base_dir)

def plot_segmented_exp_model_fit(base_dir: str | None = None) -> str:
    """Get path for segmented exponential model fit visualization."""
    return results_path("segmented_exp_model_fit.png", base_dir)

def plot_lat_model(base_dir: str | None = None) -> str:
    """Get path for latency vs model size visualization."""
    return results_path("latency_vs_model_size.png", base_dir)