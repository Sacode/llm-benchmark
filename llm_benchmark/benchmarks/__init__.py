"""Benchmarks module for LLM Benchmark."""

# Re-export types for backward compatibility
from llm_benchmark.benchmarks.benchmark_runner import BenchmarkRunner
from llm_benchmark.benchmarks.types import (
    BenchmarkRunResult,
    BenchmarkSuiteResult,
    ModelBenchmarkResult,
)

__all__ = [
    "BenchmarkRunResult",
    "BenchmarkRunner",
    "BenchmarkSuiteResult",
    "ModelBenchmarkResult",
]
