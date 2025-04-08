"""Metrics Collector for LLM Benchmark."""

import logging
from typing import Any

from llm_benchmark.metrics.types import AllMetrics, MetricRecord, ProcessedMetrics

logger = logging.getLogger(__name__)


class MetricsCollector:
    """Collector for LLM performance metrics."""

    def __init__(self) -> None:
        """Initialize the MetricsCollector."""
        self.metrics: AllMetrics = {}

    def collect_metrics(self, model_response: dict[str, Any]) -> MetricRecord:
        """Collect metrics from a model response."""
        metrics = {}

        # Extract basic metrics
        for field in [
            "eval_count",
            "eval_duration",
            "prompt_eval_count",
            "prompt_eval_duration",
            "total_duration",
            "wall_clock_time",
        ]:
            if field in model_response:
                metrics[field] = model_response.get(field)

        # Calculate tokens per second for response
        if (
            (eval_count := metrics.get("eval_count"))
            and (eval_duration := metrics.get("eval_duration"))
            and isinstance(eval_duration, (int, float))
            and eval_duration > 0
        ):
            metrics["response_tokens_per_second"] = eval_count / (eval_duration / 1e9)

        # Calculate tokens per second for prompt
        if (
            (prompt_count := metrics.get("prompt_eval_count"))
            and (prompt_duration := metrics.get("prompt_eval_duration"))
            and isinstance(prompt_duration, (int, float))
            and prompt_duration > 0
        ):
            metrics["prompt_tokens_per_second"] = prompt_count / (prompt_duration / 1e9)

        # Add model metadata
        model_name = str(model_response.get("model", "unknown"))
        metrics["model_name"] = model_name

        # Set default for total_duration if not already set
        metrics.setdefault("total_duration", model_response.get("total_duration", 0))

        metric_record = MetricRecord(**metrics)

        # Store metrics by model name
        if model_name not in self.metrics:
            self.metrics[model_name] = []

        self.metrics[model_name].append(metric_record)
        return metric_record

    def process_metrics(self, model_name: str) -> ProcessedMetrics | dict[str, float]:
        """Process metrics for a specific model and return the results."""
        if model_name not in self.metrics or not self.metrics[model_name]:
            logger.warning(f"No metrics available for model: {model_name}")
            return {}

        model_metrics = self.metrics[model_name]
        avg_metrics = self.calculate_average_metrics(model_name)

        return ProcessedMetrics(
            model_name=model_name,
            run_count=len(model_metrics),
            average_metrics=avg_metrics,
            raw_metrics=model_metrics,
        )

    def calculate_average_metrics(self, model_name: str) -> dict[str, float]:
        """Calculate average metrics for a specific model."""
        if model_name not in self.metrics or not self.metrics[model_name]:
            return {}

        model_metrics = self.metrics[model_name]
        keys_to_average = [
            "response_tokens_per_second",
            "prompt_tokens_per_second",
            "total_duration",
            "wall_clock_time",
        ]

        avg_metrics = {}
        for key in keys_to_average:
            values = [
                getattr(m, key)
                for m in model_metrics
                if getattr(m, key, None) is not None
            ]
            if values:
                avg_metrics[f"avg_{key}"] = sum(values) / len(values)

        return avg_metrics

    def get_performance_metrics(
        self, model_names: list[str]
    ) -> tuple[list[float], list[float]]:
        """Extract prompt and response performance metrics for a list of models."""
        prompt_performance = []
        response_performance = []

        for model_name in model_names:
            avg_metrics = self.calculate_average_metrics(model_name)
            prompt_performance.append(
                avg_metrics.get("avg_prompt_tokens_per_second", 0)
            )
            response_performance.append(
                avg_metrics.get("avg_response_tokens_per_second", 0)
            )

        return prompt_performance, response_performance

    def get_all_metrics(self) -> AllMetrics:
        """Get all collected metrics."""
        return self.metrics

    def clear_metrics(self, model_name: str | None = None) -> None:
        """Clear collected metrics for a specific model or all models."""
        if model_name:
            if model_name in self.metrics:
                self.metrics[model_name] = []
        else:
            self.metrics = {}
