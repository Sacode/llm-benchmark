"""Metric data structures for LLM Benchmark."""

from typing import TypeAlias

from pydantic import BaseModel, Field

Number: TypeAlias = int | float


class MetricRecord(BaseModel):
    """Single run metric record."""

    model_name: str
    eval_count: Number | None = Field(default=None, ge=0)
    eval_duration: Number | None = Field(default=None, ge=0)
    prompt_eval_count: Number | None = Field(default=None, ge=0)
    prompt_eval_duration: Number | None = Field(default=None, ge=0)
    response_tokens_per_second: float | None = Field(default=None, ge=0)
    prompt_tokens_per_second: float | None = Field(default=None, ge=0)
    total_duration: Number | None = Field(default=None, ge=0)
    wall_clock_time: Number | None = Field(default=None, ge=0)


class ProcessedMetrics(BaseModel):
    """Aggregated metrics for a model."""

    model_name: str
    run_count: int = Field(ge=1)
    average_metrics: dict[str, float]
    raw_metrics: list[MetricRecord]


AllMetrics: TypeAlias = dict[str, list[MetricRecord]]
