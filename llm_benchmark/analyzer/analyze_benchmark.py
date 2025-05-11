"""
Benchmark analysis workflow orchestration.

This module coordinates the complete analysis of LLM benchmark results including:
- Data loading and preprocessing
- Performance metric calculation
- Visualization generation
- Scaling analysis
- Empirical model training
"""

import json
import logging
import warnings
from pathlib import Path

import seaborn as sns
from sklearn.exceptions import ConvergenceWarning

from llm_benchmark.analyzer.loader import load_results
from llm_benchmark.analyzer.models import (
    FeaturesDataSchema,
    ScalingDataSchema,
    SummaryDataSchema,
    TrainDataSchema,
)
from llm_benchmark.analyzer.performance_models.base import BasePerformanceModel
from llm_benchmark.analyzer.performance_models.log_linear import (
    LogLinearModel,
    SimplifiedLogLinearModel,
)
from llm_benchmark.analyzer.performance_models.roof import PhysicalModel, RoofModel
from llm_benchmark.analyzer.performance_models.segmented import (
    SegmentedExperimentalModel,
    SegmentedModel,
)
from llm_benchmark.analyzer.performance_models.visualize import (
    visualize_fit,
    visualize_scaling_results,
)
from llm_benchmark.analyzer.plotter import plot_latency_vs_batch, plot_tps_vs_batch
from llm_benchmark.analyzer.processor import preprocess_data
from llm_benchmark.analyzer.scaler import scaling_analysis

# Suppress ConvergenceWarning for Ridge if alpha is small or iterations are limited
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Configure logging at module level
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main(results_dir: Path) -> None:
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

    raw_data, results_file = load_results(results_dir)
    results_dir = results_file.parent

    if raw_data is None:
        logger.error("No valid benchmark results found - exiting analysis")
        return

    df = preprocess_data(raw_data)
    df.to_csv(results_dir / "benchmark_results.csv", index=False)

    # Summarize data with grouping by model_name and calculating required statistics
    summary = (
        df.groupby("model_name")
        .agg(
            avg_tps=("output_tps", "mean"),
            avg_latency=("output_token_latency", "mean"),
            avg_prompt_tps=("prompt_tps", "mean"),
            model_size_b=("model_size_b", "first"),
        )
        .reset_index()
    )

    # Validate summary DataFrame schema after creation
    summary = SummaryDataSchema.validate(summary)
    summary.to_csv(results_dir / "benchmark_summary.csv", index=False)

    logger.info("Generating performance visualizations")
    sns.set_theme(style="whitegrid")
    plot_tps_vs_batch(df, results_dir)
    plot_latency_vs_batch(df, results_dir)

    scaling_results = scaling_analysis(summary, results_dir)

    train_df = TrainDataSchema.empty()
    train_df["model_name"] = df["model_name"]
    train_df["model_size_b"] = df["model_size_b"]
    train_df["model_bits_per_param"] = df["model_bits_per_param"]
    train_df["context_length"] = df["context_length"]
    train_df["batch_size"] = df["batch_size"]
    train_df["seq_length"] = df["output_length"]
    train_df["tokens_total"] = df["output_tokens"]
    train_df["target"] = df["output_tps"]
    train_df = train_df.copy()

    roof_model = RoofModel()
    physical_model = PhysicalModel()
    segmented_experimental = SegmentedExperimentalModel()
    performance_models: list[BasePerformanceModel] = [
        LogLinearModel(),
        SimplifiedLogLinearModel(),
        SegmentedModel(),
        segmented_experimental,
        roof_model,
        physical_model,
    ]

    trains_results = {
        pm.model_slug: pm.train(train_df).model_dump() for pm in performance_models
    }

    analysis_output = {
        "source_file": str(results_file),
        "summary_statistics": summary.to_dict(orient="records"),
        "scaling_analysis": scaling_results,
        "empirical_models": trains_results,
    }

    with open(results_dir / "analysis_results.json", "w") as f:
        json.dump(analysis_output, f, indent=4)

    for pm in performance_models:
        visualize_fit(train_df, pm, results_dir / f"{pm.model_slug}_fit.png")

    by_model_df_builder = (
        train_df[["model_name", "model_size_b", "model_bits_per_param"]]
        .drop_duplicates()
        .copy()
    )
    by_model_df_builder["context_length"] = 1024
    by_model_df_builder["batch_size"] = 1
    by_model_df_builder["seq_length"] = 1024
    by_model_df_builder["tokens_total"] = (
        by_model_df_builder["batch_size"] * by_model_df_builder["seq_length"]
    )

    scaling_model = physical_model

    by_model_df = FeaturesDataSchema.validate(by_model_df_builder)

    seq_lengths = [1024, 1024 * 8, 1024 * 8**2]

    scaling_df = by_model_df[["model_name", "model_size_b"]].copy()
    scaling_df["tps_b1_s1024"] = scaling_model.predict(by_model_df)

    for seq_length in seq_lengths:
        scaling_df[f"b_max_s{seq_length}"] = by_model_df["model_size_b"].apply(
            lambda ms, sl=seq_length, pm=scaling_model: pm.calc_batch_scaling(ms, sl)
        )

        by_model_df["context_length"] = seq_length
        by_model_df["batch_size"] = scaling_df[f"b_max_s{seq_length}"]
        by_model_df["seq_length"] = seq_length
        by_model_df["tokens_total"] = scaling_df[f"b_max_s{seq_length}"] * seq_length
        scaling_df[f"b_max_s{seq_length}_tps"] = scaling_model.predict(by_model_df)

    scaling_df_validated = ScalingDataSchema.validate(scaling_df)
    scaling_df_validated = scaling_df_validated.sort_values("model_size_b")

    scaling_csv_path = results_dir / "scaling.csv"
    scaling_df_validated.to_csv(scaling_csv_path)
    visualize_scaling_results(scaling_df_validated, results_dir)

    logger.info(f"Analysis results saved to: {results_dir}")
    logger.info("Benchmark analysis completed successfully")
