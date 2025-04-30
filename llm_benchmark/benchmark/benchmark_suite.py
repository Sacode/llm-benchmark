"""Benchmark suite for running multiple LLM benchmarks with different configurations."""

import asyncio
import logging
import os
from typing import Any

from vllm import AsyncEngineArgs

from llm_benchmark.benchmark.benchmark import Benchmark
from llm_benchmark.benchmark.benchmark_planner import generate_benchmark_plan
from llm_benchmark.benchmark.collect_env import get_env_info
from llm_benchmark.benchmark.models import (
    BenchmarkResult,
    BenchmarkSuiteResult,
)
from llm_benchmark.benchmark_types import (
    PlannerMode,
    ModelDefinition,
    RunCountFactorMode,
    todict,
)

logger: logging.Logger = logging.getLogger(__name__)


async def run_all(
    models: list[ModelDefinition],
    context_lengths: list[int],
    batch_sizes: list[int],
    prompt_len: int,
    engine_args: dict[str, Any],
    output_path: str,
    planner_mode: PlannerMode = PlannerMode.FULL,
    run_count: int = 2,
    run_count_factor_mode: RunCountFactorMode = RunCountFactorMode.EQUAL_COMPLEXITY_LOG,
    complexity_limit: int | None = None,
    collect_outputs: bool = False,
    dryrun: bool = False,
) -> BenchmarkSuiteResult:
    """
    Run all benchmarks in the suite according to the specified configuration.

    Args:
        models: List of model definitions to benchmark
        context_lengths: List of context lengths to test
        batch_sizes: List of batch sizes to test
        prompt_len: Length of prompt to use
        engine_args: Engine configuration arguments
        output_path: Path to save results
        planner_mode: Type of benchmark to run
        complexity_limit: Optional complexity limit for benchmark planning
        collect_outputs: Whether to collect model outputs
        dryrun: If True, perform a dry run without executing benchmarks

    Returns:
        BenchmarkSuiteResult containing all benchmark results

    """
    logger.info("Benchmarking suite...")

    if "use_v1" in engine_args:
        logger.info(f"Using vLLM v1 engine: {engine_args["use_v1"]}")
        os.environ["VLLM_USE_V1"] = str(engine_args.pop("use_v1"))

    env_info = get_env_info()

    results: BenchmarkSuiteResult = BenchmarkSuiteResult(
        env_info=env_info._asdict(),
        benchmark_results=[],
    )

    gpu_memory_utilization = 0.9
    if "gpu_memory_utilization" in engine_args:
        gpu_memory_utilization = float(engine_args["gpu_memory_utilization"])

    if complexity_limit:
        complexity_limit = int(complexity_limit * gpu_memory_utilization)

    kv_cache_bits_per_param = models[
        0
    ].bits_per_param  # TODO: fix this with ModelFamily

    if "kv_cache_dtype" in engine_args:
        kv_cache_dtype = str(engine_args["kv_cache_dtype"])
        if kv_cache_dtype.startswith("fp8"):
            kv_cache_bits_per_param = 8

    try:
        plan = generate_benchmark_plan(
            models,
            kv_cache_bits_per_param,
            context_lengths,
            batch_sizes,
            prompt_len,
            complexity_limit,
            planner_mode,
            run_count,
            run_count_factor_mode,
        )
    except Exception as e:
        logger.error(f"Error generating benchmark plan:\n{e}")
        raise

    for i, benchmark_settings in enumerate(plan):
        logger.info(
            "Running benchmark %s/%s for model %s, context length %s, batch size %s...",
            i + 1,
            len(plan),
            benchmark_settings.model,
            benchmark_settings.context_length,
            benchmark_settings.batch_size,
        )

        try:
            parts = benchmark_settings.model.name.split(":", 1)
            model_name = parts[0]
            revision = parts[1] if len(parts) > 1 else None

            merged_engine_args = dict(engine_args)
            merged_engine_args.update(
                model=model_name,
                revision=revision,
                max_num_seqs=benchmark_settings.batch_size,
                max_model_len=benchmark_settings.context_length,
                gpu_memory_utilization=gpu_memory_utilization,
            )
            benchmark_engine_args = AsyncEngineArgs(**merged_engine_args)
        except Exception as e:
            logger.error(f"Error creating engine_args:\n{e}")
            raise

        async with Benchmark(
            benchmark_settings,
            benchmark_engine_args,
            collect_outputs=collect_outputs,
            dryrun=dryrun,
        ) as benchmark:
            try:
                result = await benchmark.run()
            except (KeyboardInterrupt, asyncio.CancelledError):
                logger.info("Benchmark interrupted.")
                raise
            except BaseException as e:
                logger.error(f"Error running benchmark:\n{e}", exc_info=True)
                result = BenchmarkResult(
                    benchmark_settings=benchmark_settings,
                    engine_args=engine_args,
                    start_time=0,
                    end_time=0,
                    warmup=None,
                    benchmark_metrics=None,
                    cooldown=None,
                    success=False,
                    exception=todict(e),
                )
        results.benchmark_results.append(result)

        # Save preliminary results to file
        output_file = os.path.join(output_path, "benchmark_results.json")
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(results.model_dump_json(indent=2))

    return results
