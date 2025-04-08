from __future__ import annotations

import logging
import time

from typing_extensions import Self

from llm_benchmark.benchmarks.result_processor import ResultProcessor
from llm_benchmark.benchmarks.types import (
    BenchmarkResultEntry,
    BenchmarkResults,
    BenchmarkRunResult,
    BenchmarkSuiteResult,
)
from llm_benchmark.metrics.metrics_collector import MetricsCollector
from llm_benchmark.models.model_manager import ModelManager

logger = logging.getLogger(__name__)


class BenchmarkRunner:
    """
    Minimal runner for executing a single LLM benchmark.
    """

    model_manager: ModelManager
    metrics_collector: MetricsCollector
    result_processor: ResultProcessor

    def __init__(
        self: Self,
        model_manager: ModelManager,
        metrics_collector: MetricsCollector,
    ) -> None:
        self.model_manager = model_manager
        self.metrics_collector = metrics_collector
        self.result_processor = ResultProcessor()

    def run_single_benchmark(
        self: Self,
        model_name: str,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> BenchmarkRunResult:
        logger.info(f"Running benchmark on model: {model_name}")

        try:
            # Run the model (assumes model is already loaded)
            start_time = time.time()
            response = self.model_manager.run_model(
                model_name=model_name,
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            end_time = time.time()
            elapsed_time = end_time - start_time

            # Add additional timing information to response
            response_dict = (
                response.model_dump()
                if hasattr(response, "model_dump")
                else dict(response)
            )
            response_dict["wall_clock_time"] = elapsed_time

            # Submit raw metrics to MetricsCollector
            self.metrics_collector.collect_metrics(response_dict)

            # Create benchmark result
            result = self.result_processor.create_benchmark_run_result(
                model_name=model_name,
                prompt=prompt,
                response=response_dict,
                elapsed_time=elapsed_time,
            )

            return result

        except Exception as e:
            logger.error(f"Benchmark failed for model {model_name}: {e}")
            raise RuntimeError(f"Benchmark failed for model {model_name}: {e}") from e
