"""
Data processing utilities for benchmark results.

This module provides functions for preprocessing and summarizing
LLM benchmark results including:
- Calculating performance metrics
- Generating summary statistics
- Data validation and cleaning
"""

import logging
import statistics

from pandera.typing import DataFrame

from llm_benchmark.benchmark.models import BenchmarkSuiteResult

from .models import PreprocessedDataSchema

# Configure logging at module level
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def preprocess_data(
    raw_data: BenchmarkSuiteResult,
) -> DataFrame[PreprocessedDataSchema]:
    """
    Preprocess raw benchmark results into DataFrame with calculated metrics.

    Args:
        raw_data: BenchmarkSuiteResult instance containing raw benchmark results.

    Returns:
        DataFrame[PreprocessedDataSchema]: Processed DataFrame with columns:
            - model_name: Model name
            - model_size_b: Model size in billions of params
            - model_bits_per_param: Model bits per parameter
            - context_length: Context length setting
            - batch_size: Batch size setting
            - prompt_len: Prompt length setting
            - prompt_duration: Prompt processing time (seconds)
            - output_duration: Generation time (seconds)
            - total_duration: Total request time (seconds)
            - output_tokens: Estimated output tokens
            - prompt_tokens: Estimated prompt tokens
            - output_tps: Tokens per second for generation
            - output_token_latency: Latency per output token
            - prompt_tps: Tokens per second for prompt processing

    Raises:
        ValueError: If input data is invalid or missing required fields

    """
    # Build list of processed records from model properties
    processed_records = []
    for result in raw_data.benchmark_results:
        settings = result.benchmark_settings
        model_name = settings.model.name
        benchmark_data = result.benchmark_metrics

        if not benchmark_data:
            logger.warning("No benchmark data found for model: %s", model_name)
            continue

        prompt_duration_s_list = [
            (bm.first_token_time - bm.start_time) / 1e9 for bm in benchmark_data
        ]
        output_duration_s_list = [
            (bm.end_time - bm.first_token_time) / 1e9 for bm in benchmark_data
        ]

        prompt_duration_s = statistics.mean(prompt_duration_s_list)
        prompt_duration_pstdev = statistics.pstdev(prompt_duration_s_list)
        prompt_duration_pvariance = statistics.pvariance(prompt_duration_s_list)
        output_duration_s = statistics.mean(output_duration_s_list)
        output_duration_pstdev = statistics.pstdev(output_duration_s_list)
        output_duration_pvariance = statistics.pvariance(output_duration_s_list)
        total_duration_s = (
            statistics.mean([bm.end_time - bm.start_time for bm in benchmark_data])
        ) / 1e9

        output_length = settings.context_length - settings.prompt_len
        prompt_tokens = settings.prompt_len * settings.batch_size
        output_tokens = output_length * settings.batch_size
        prompt_tps = prompt_tokens / prompt_duration_s
        output_tps = output_tokens / output_duration_s
        output_token_latency = output_duration_s / output_tokens
        prompt_tps_per_batch = prompt_tps / settings.batch_size
        output_tps_per_batch = output_tps / settings.batch_size
        model_size_b = settings.model.size_b
        model_bits_per_param = (
            settings.model.quantization_bits
            if settings.model.quantization_bits
            else settings.model.bits_per_param
        )

        record = {
            "model_name": model_name,
            "model_size_b": model_size_b,
            "model_bits_per_param": model_bits_per_param,
            "context_length": settings.context_length,
            "batch_size": settings.batch_size,
            "prompt_length": settings.prompt_len,
            "output_length": output_length,
            "prompt_duration": prompt_duration_s,
            "output_duration": output_duration_s,
            "total_duration": total_duration_s,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "prompt_tps": prompt_tps,
            "output_tps": output_tps,
            "output_token_latency": output_token_latency,
            "prompt_tps_per_batch": prompt_tps_per_batch,
            "output_tps_per_batch": output_tps_per_batch,
            "prompt_duration_pstdev": prompt_duration_pstdev,
            "output_duration_pstdev": output_duration_pstdev,
            "prompt_duration_pvariance": prompt_duration_pvariance,
            "output_duration_pvariance": output_duration_pvariance,
        }

        processed_records.append(record)

    # Create DataFrame from processed records
    benchmark_df = DataFrame[PreprocessedDataSchema](processed_records)
    logger.info("Successfully preprocessed %d benchmark records", len(benchmark_df))
    return benchmark_df
