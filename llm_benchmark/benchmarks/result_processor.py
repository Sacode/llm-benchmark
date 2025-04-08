import logging
from typing import cast

from tqdm import tqdm

from llm_benchmark.benchmarks.types import (
    BenchmarkRunResult,
    BenchmarkSuiteResult,
    ModelBenchmarkResult,
)

logger = logging.getLogger(__name__)


class ResultProcessor:
    """Processor for benchmark results."""

    @staticmethod
    def create_benchmark_suite_result(
        models: list[str],
        prompts: list[str],
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        runs_per_model: int = 1,
    ) -> BenchmarkSuiteResult:
        return BenchmarkSuiteResult(
            models=models,
            prompts=prompts,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            runs_per_model=runs_per_model,
        )

    @staticmethod
    def create_model_benchmark_result(model_name: str) -> ModelBenchmarkResult:
        return ModelBenchmarkResult(model_name=model_name)

    @staticmethod
    def create_benchmark_run_result(
        model_name: str,
        prompt: str,
        response: dict[str, object],
        elapsed_time: float,
        run_id: int | None = None,
        prompt_id: int | None = None,
    ) -> BenchmarkRunResult:
        return BenchmarkRunResult(
            model_name=model_name,
            prompt_length=len(prompt),
            response_length=len(cast(str, response.get("response", ""))),
            response=response.get("response", ""),
            wall_clock_time=elapsed_time,
            run_id=run_id,
            prompt_id=prompt_id,
        )

    @staticmethod
    def create_error_result(
        model_name: str,
        prompt: str,
        error: Exception,
        run_id: int | None = None,
        prompt_id: int | None = None,
    ) -> BenchmarkRunResult:
        return BenchmarkRunResult(
            model_name=model_name,
            prompt_length=len(prompt),
            response_length=0,
            response="",
            wall_clock_time=0.0,
            run_id=run_id,
            prompt_id=prompt_id,
            error=str(error),
        )

    @staticmethod
    def create_progress_bar(total_runs: int) -> tqdm:
        return tqdm(total=total_runs, desc="Running benchmarks")
