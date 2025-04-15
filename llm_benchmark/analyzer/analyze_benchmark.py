import json
import logging
import os
import warnings

import seaborn as sns
from sklearn.exceptions import ConvergenceWarning

# Import from newly created modules
from .analysis import train_and_evaluate_models
from .constants import (
    RESULTS_DIR,
)
from .loader import load_results, save_summary
from .plotter import plot_latency_vs_batch, plot_tps_vs_batch
from .processor import preprocess_data, summarize_data
from .scaler import scaling_analysis

# Suppress ConvergenceWarning for Ridge if alpha is small or iterations are limited
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Configure logging at module level
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)





def main(results_dir: str = None):
    """
    Orchestrate the complete benchmark analysis workflow.
    
    This function coordinates the entire benchmark analysis process including:
    1. Loading and validating benchmark results
    2. Preprocessing and calculating metrics
    3. Generating summary statistics
    4. Creating visualizations
    5. Performing scaling analysis
    6. Training empirical models
    7. Saving all results to output files
    
    Args:
        results_dir: Optional path to directory for results. If None, uses default.
    
    The workflow includes:
    - Loading the latest benchmark results JSON file
    - Calculating performance metrics (TPS, Latency, etc.)
    - Generating summary statistics by model
    - Creating plots of performance vs batch size
    - Analyzing scaling relationships using power law fits
    - Training and evaluating empirical models
    - Saving all results to CSV, JSON and image files
    
    Returns:
        None: All results are saved to files rather than returned
        
    Raises:
        FileNotFoundError: If no benchmark results file is found
        ValueError: If input data is invalid or missing required columns
        IOError: If output files cannot be written

    """
    logger.info("Starting benchmark analysis workflow")
    results_dir = results_dir or RESULTS_DIR
    os.makedirs(results_dir, exist_ok=True)

    df, results_file = load_results(results_dir)
    if df is None:
        logger.error("No valid benchmark results found - exiting analysis")
        return

    try:
        df = preprocess_data(df)
        summary = summarize_data(df)
        save_summary(summary, results_dir)

        logger.info("Generating performance visualizations")
        sns.set_theme(style="whitegrid")
        plot_tps_vs_batch(df, results_dir)
        plot_latency_vs_batch(df, results_dir)

        scaling_results = scaling_analysis(summary)
        empirical_models = train_and_evaluate_models(df)

        analysis_output = {
            "source_file": results_file,
            "summary_statistics": summary.to_dict(orient='records'),
            "scaling_analysis": scaling_results,
            "empirical_models": empirical_models
        }

        analysis_json_path = os.path.join(results_dir, "analysis_results.json")
        try:
            with open(analysis_json_path, 'w') as f:
                json.dump(analysis_output, f, indent=4)
            logger.info(f"Analysis results saved to: {analysis_json_path}")
        except Exception as e:
            logger.error(f"Error saving analysis JSON: {e}")
            raise

        logger.info("Benchmark analysis completed successfully")
    except Exception as e:
        logger.error(f"Error during benchmark analysis: {e}")
        raise


if __name__ == "__main__":
    main()
