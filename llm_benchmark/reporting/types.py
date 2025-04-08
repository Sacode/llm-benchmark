"""Reporting data structures for LLM Benchmark."""

from pydantic import BaseModel, Field

from llm_benchmark.metrics.types import Number

__all__ = [
    "AnalysisResults",
    "BenchmarkModelResult",
    "BenchmarkResults",
    "DataPoints",
    "FullReport",
]


class BenchmarkModelResult(BaseModel):
    """Metrics summary for a single model."""

    model_name: str
    average_metrics: dict[str, float]


class BenchmarkResults(BaseModel):
    """Benchmark results for multiple models."""

    benchmark_results: list[BenchmarkModelResult]
    models: list[str]
    prompts: list[str]
    runs_per_model: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int | None = Field(default=None, ge=1)


class DataPoints(BaseModel):
    """Data points for scaling analysis."""

    model_sizes: list[Number] = Field(default_factory=list)
    performance_metrics: list[Number] = Field(default_factory=list)


class AnalysisResults(BaseModel):
    """Results of scaling analysis."""

    data_points: DataPoints
    coefficient_a: Number | None = None
    exponent_b: Number | None = None
    r_squared: Number | None = None
    metric_name: str
    formula: str | None = None


class FullReport(BaseModel):
    """Full benchmark and analysis report."""

    benchmark_results: BenchmarkResults
    analysis_results: AnalysisResults
