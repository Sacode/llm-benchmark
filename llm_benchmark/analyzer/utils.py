"""Utility functions for analyzing benchmark results."""

import os
import re
from pathlib import Path

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
"""Base directory path where the analyzer module is located."""

DEFAULT_RESULTS_DIR = os.path.join(BASE_DIR, "..", "..", "results")
"""Default directory path where benchmark results and analysis files are stored."""
RESULTS_FILE = "benchmark_results.json"


def find_latest_results_file(base_dir: Path | None = None) -> Path:
    """
    Try to find the latest results file (timestamped or not).

    Looks for timestamped subdirectories in the results directory, picks the latest one,
    and returns the path to 'benchmark_results.json' within it.
    If no timestamped directories are found or the file doesn't exist,
    it falls back to the default 'benchmark_results.json' in the results directory.

    Parameters
    ----------
    base_dir : Optional[str]
        Optional base directory to override the default results directory.

    Returns
    -------
    str
        The path to the latest benchmark results JSON file.

    Raises
    ------
    FileNotFoundError
        If no 'benchmark_results.json' file can be found.

    """
    results_dir = base_dir if base_dir else Path(DEFAULT_RESULTS_DIR)

    # Look for timestamped subdirs, pick the latest, else fallback to default
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)  # Ensure results dir exists

    default_results = os.path.join(results_dir, RESULTS_FILE)
    if os.path.exists(default_results):
        return Path(default_results)

    subdirs = [
        d
        for d in os.listdir(results_dir)
        if os.path.isdir(os.path.join(results_dir, d))
    ]
    timestamped = sorted(
        [d for d in subdirs if re.match(r"\d{8}_\d{6}", d)], reverse=True
    )
    if timestamped:
        candidate = os.path.join(results_dir, timestamped[0], RESULTS_FILE)
        if os.path.exists(candidate):
            return Path(candidate)

    raise FileNotFoundError(f"No benchmark_results.json found in {results_dir}")
