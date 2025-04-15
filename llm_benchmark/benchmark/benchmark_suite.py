import asyncio
import logging
import os

from vllm import AsyncEngineArgs

from llm_benchmark.benchmark.benchmark import Benchmark
from llm_benchmark.benchmark.benchmark_planner import generate_benchmark_plan
from llm_benchmark.benchmark.benchmark_types import (
    BenchmarkResult,
    BenchmarkSuiteResult,
    BenchmarkType,
)
from llm_benchmark.benchmark.collect_env import get_env_info
from llm_benchmark.benchmark_types import ModelDefinition

logger: logging.Logger = logging.getLogger(__name__)


async def run_all(
    models: list[ModelDefinition],
    context_lengths: list[int],
    batch_sizes: list[int],
    prompt_len: int,
    engine_args: dict[str, object],
    output_path: str,
    benchmark_type: BenchmarkType = BenchmarkType.FULL,
    complexity_limit: int = None,
    collect_outputs: bool = False
) -> BenchmarkSuiteResult:

    logger.info("Benchmarking suite...")
    env_info = get_env_info()

    results: BenchmarkSuiteResult = BenchmarkSuiteResult(
        env_info=env_info,
        benchmark_results=[],
    )

    plan = generate_benchmark_plan(
        models, context_lengths, batch_sizes, prompt_len, complexity_limit, benchmark_type)

    for benchmark_settings in plan:
        benchmark_engine_args = AsyncEngineArgs(
            **engine_args,
            model=benchmark_settings.model.name,
            max_num_seqs=benchmark_settings.batch_size,
            max_model_len=benchmark_settings.context_length,
            enable_prefix_caching=False,
            # kv_cache_dtype="fp8",
        )

        logger.info(
            f"--- Running benchmark for model {benchmark_settings.model}, context length {benchmark_settings.context_length}, batch size {benchmark_settings.batch_size}..."
        )
        async with Benchmark(benchmark_settings, benchmark_engine_args, collect_outputs=collect_outputs) as benchmark:
            try:
                result = await benchmark.run()
            except (KeyboardInterrupt, asyncio.CancelledError):
                logger.info("Benchmark interrupted.")
                raise
            except BaseException as e:
                logger.error(
                    f"Error running benchmark:\n{e}"
                )
                result = BenchmarkResult(
                    benchmark_settings=benchmark_settings,
                    engine_args=engine_args,
                    start_time=0,
                    end_time=0,
                    warmup=None,
                    benchmark=None,
                    cooldown=None,
                    success=False,
                    exception=e,
                )
        results.benchmark_results.append(result)

        # Save preliminary results to file
        output_file = os.path.join(
            output_path, "benchmark_results.json")
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(results.model_dump_json(indent=2))

    return results