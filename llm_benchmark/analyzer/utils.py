"""Utility functions for analyzing benchmark results."""

import os
import re
from pathlib import Path

from .constants import get_results_dir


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
    results_dir = get_results_dir(base_dir)

    # Look for timestamped subdirs, pick the latest, else fallback to default
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)  # Ensure results dir exists

    subdirs = [
        d
        for d in os.listdir(results_dir)
        if os.path.isdir(os.path.join(results_dir, d))
    ]
    timestamped = sorted(
        [d for d in subdirs if re.match(r"\d{8}_\d{6}", d)], reverse=True
    )
    if timestamped:
        candidate = os.path.join(results_dir, timestamped[0], "benchmark_results.json")
        if os.path.exists(candidate):
            return Path(candidate)

    default_results = os.path.join(results_dir, "benchmark_results.json")
    if os.path.exists(default_results):
        return Path(default_results)

    raise FileNotFoundError(f"No benchmark_results.json found in {results_dir}")
