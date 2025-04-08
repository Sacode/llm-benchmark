"""
Type definitions for the benchmarks module.

This module contains Pydantic models used throughout the benchmarks module.
"""

from pydantic import BaseModel, Field


class BenchmarkRunResult(BaseModel):
    """Result of a single benchmark run."""

    model_name: str
    prompt_length: int
    response_length: int
    response: str
    wall_clock_time: float
    run_id: int | None = None
    prompt_id: int | None = None
    error: str | None = None


class ModelBenchmarkResult(BaseModel):
    """Results for a specific model's benchmark runs."""

    model_name: str
    runs: list[BenchmarkRunResult] = Field(default_factory=list)
    error: str | None = None


class BenchmarkSuiteResult(BaseModel):
    """Results of a benchmark suite run on multiple models."""

    models: list[str]
    prompts: list[str]
    system_prompt: str | None = None
    temperature: float = 0.7
    max_tokens: int | None = None
    runs_per_model: int = 1
    benchmark_results: list[ModelBenchmarkResult] = Field(default_factory=list)


class BenchmarkResultEntry(BaseModel):
    """Entry for a single model's benchmark result."""

    model_name: str
    error: str | None = None
    average_metrics: dict[str, float] = Field(default_factory=dict)


class BenchmarkResults(BaseModel):
    """Results of benchmarks run on multiple models."""

    models: list[str]
    prompts: list[str]
    system_prompt: str | None = None
    temperature: float = 0.7
    max_tokens: int | None = None
    runs_per_model: int = 1
    benchmark_results: list[BenchmarkResultEntry] = Field(default_factory=list)
    total_duration: float = 0.0


class ReportFiles(BaseModel):
    """Paths to generated report files."""

    prompt: str | dict[str, str] | None = None
    response: str | dict[str, str] | None = None
    raw: str | None = None
    output_dir: str | None = None
