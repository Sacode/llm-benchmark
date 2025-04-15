import json
import logging
from pathlib import Path

import pandas as pd

from .constants import RESULTS_DIR
from .utils import find_latest_results_file

# Configure logging at module level
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_results(results_dir: str = None) -> tuple[pd.DataFrame | None, Path | None]:
    """
    Load the latest benchmark results JSON file and return as a DataFrame and Path.
    
    Args:
        results_dir: Optional path to directory containing results. If None, uses default.

    """
    try:
        results_file = Path(find_latest_results_file(results_dir))
        logger.info(f"Loading benchmark results from: {results_file}")
    except FileNotFoundError as e:
        logger.error(f"Results file not found: {e}")
        return None, None

    try:
        with results_file.open('r') as f:
            results_data = json.load(f)
    except json.JSONDecodeError:
        logger.error(f"Invalid JSON format in results file: {results_file}")
        return None, None
    except Exception as e:
        logger.error(f"Unexpected error loading results file: {e}")
        return None, None

    if not results_data:
        logger.warning("Results file contains no data")
        return None, None

    df = pd.DataFrame(results_data)
    logger.info(f"Successfully loaded {len(df)} benchmark records")
    return df, results_file


def save_summary(summary: pd.DataFrame, results_dir: str = None) -> None:
    """
    Save summary DataFrame to CSV file.
    
    Args:
        summary: DataFrame containing benchmark summary statistics to save
        results_dir: Optional path to directory for results. If None, uses default.
        
    Raises:
        ValueError: If input DataFrame is empty
        IOError: If file cannot be written

    """
    if summary.empty:
        raise ValueError("Cannot save empty DataFrame")
        
    summary_path = os.path.join(results_dir or RESULTS_DIR, "benchmark_summary.csv")
    try:
        summary.to_csv(summary_path, index=False)
        logger.info(f"Benchmark summary saved to: {summary_path}")
    except PermissionError as e:
        logger.error(f"Permission denied when saving summary: {e}")
        raise
    except Exception as e:
        logger.error(f"Error saving summary CSV: {e}")
        raise OSError(f"Failed to save summary: {e}") from e