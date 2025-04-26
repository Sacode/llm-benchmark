"""
Data loading and saving utilities for benchmark results.

Provides functions to:
- Load benchmark results from JSON files
- Save processed results to CSV files
- Handle file paths and error cases
"""

import logging
from pathlib import Path

from llm_benchmark.benchmark.models import BenchmarkSuiteResult

from .utils import find_latest_results_file

logger = logging.getLogger(__name__)


def load_results(
    results_dir: Path | None = None,
) -> tuple[BenchmarkSuiteResult, Path]:
    """
    Load the latest benchmark results JSON file and return raw data with file path.

    Args:
        results_dir: Optional path to directory containing results.
        If None, uses default location from constants.

    Returns:
        tuple: (raw_data, file_path) where raw_data is the parsed JSON content,
               or (None, None) if loading failed.

    """
    results_file = find_latest_results_file(results_dir)
    logger.info(f"Loading benchmark results from: {results_file}")

    results_string = results_file.read_text()
    results_data = BenchmarkSuiteResult.model_validate_json(results_string)

    if not results_data:
        raise ValueError("No benchmark results found.")

    return results_data, results_file
