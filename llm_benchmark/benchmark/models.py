"""
Pydantic models for benchmark configuration and results.

This module defines the data structures used throughout the benchmark system,
including:
- Benchmark configuration settings
- Performance metrics collection
- Benchmark result storage
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, SerializeAsAny

from llm_benchmark.benchmark_types import ModelDefinition


class BenchmarkSettings(BaseModel):
    """Configuration settings for a benchmark run."""

    model: ModelDefinition
    context_length: int
    batch_size: int
    prompt_len: int
    run_count: int = 1


class OutputMetrics(BaseModel):
    """Metrics collected for a single request output."""

    request_id: str
    outputs_token_count: int
    time: int


class BatchMetrics(BaseModel):
    """Metrics collected for a batch of requests."""

    start_time: int
    first_token_time: int
    end_time: int
    outputs: list[OutputMetrics]


class BenchmarkResult(BaseModel):
    """Results from a single benchmark run."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    benchmark_settings: BenchmarkSettings
    engine_args: dict[str, Any]
    vllm_config: dict[str, Any] | None = None
    start_time: int
    end_time: int
    benchmark_metrics: list[BatchMetrics] | None = None
    success: bool = True
    exception: SerializeAsAny[BaseException] | None = None


class BenchmarkSuiteResult(BaseModel):
    """Aggregated results from a benchmark suite run."""

    env_info: dict[str, Any]
    benchmark_results: list[BenchmarkResult]
