"""
Benchmark execution logic for LLM performance testing.

This module contains the core benchmark execution logic including:
- Prompt generation
- Benchmark execution
- Performance metric collection
"""

import gc
import logging
import time
from types import TracebackType

import torch
from vllm import AsyncEngineArgs, SamplingParams, TokensPrompt
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.engine.protocol import EngineClient
from vllm.v1.engine.async_llm import AsyncLLM

from llm_benchmark.benchmark.models import (
    BatchMetrics,
    BenchmarkResult,
    BenchmarkSettings,
)
from llm_benchmark.benchmark.output_collector import OutputCollector
from llm_benchmark.benchmark_types import todict

logger: logging.Logger = logging.getLogger(__name__)


def build_random_prompts(
    prompt_len: int, batch_size: int, vocab_size: int
) -> list[TokensPrompt]:
    """
    Generate random prompts for benchmark testing.

    Args:
        prompt_len: Length of each prompt in tokens
        batch_size: Number of prompts to generate
        vocab_size: Size of vocabulary for random token selection

    Returns:
        List of randomly generated TokensPrompt objects

    """
    prompts = [
        TokensPrompt(
            prompt_token_ids=torch.randint(vocab_size, size=(prompt_len,)).tolist()
        )
        for _ in range(batch_size)
    ]
    return prompts


class Benchmark:
    """
    Main benchmark execution class.

    Handles the full lifecycle of benchmark execution including:
    - Initialization with benchmark settings
    - Context management for resource cleanup
    - Batch execution and metric collection
    """

    def __init__(
        self,
        settings: BenchmarkSettings,
        engine_args: AsyncEngineArgs,
        collect_outputs: bool = False,
        dryrun: bool = False,
    ) -> None:
        """
        Initialize benchmark with settings and engine configuration.

        Args:
            settings: Benchmark configuration parameters
            engine_args: vLLM engine configuration
            collect_outputs: Whether to collect output tokens (memory intensive)
            dryrun: If True, perform a dry run without executing benchmarks

        """
        self.settings = settings
        self.engine_args = engine_args
        self.collect_outputs = collect_outputs
        self.dryrun = dryrun

    async def __aenter__(self) -> "Benchmark":
        """
        Async context manager entry point.

        Initializes LLM engine and resources.

        Returns:
            The benchmark instance

        """
        self.llm: EngineClient = AsyncLLMEngine.from_engine_args(self.engine_args)
        self.llm_v0: AsyncLLMEngine | None = None
        self.llm_v1: AsyncLLM | None = None
        if isinstance(self.llm, AsyncLLM):
            self.llm_v1 = self.llm
        else:
            self.llm_v0 = self.llm

        self.sampling_params = SamplingParams(
            max_tokens=self.settings.context_length - self.settings.prompt_len,
            temperature=2,
            stop=[],
        )
        tokenizer = await self.llm.get_tokenizer()
        self.vocab_size = tokenizer.vocab_size  # type: ignore[union-attr]
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """
        Async context manager exit point.

        Cleans up resources and handles any exceptions.

        Args:
            exc_type: Exception type if any
            exc_val: Exception value if any
            exc_tb: Traceback if any

        """
        if self.llm_v0:
            self.llm_v0.shutdown_background_loop()
            del self.llm_v0.engine.model_executor
            del self.llm_v0.engine
            del self.llm_v0
        if self.llm_v1:
            self.llm_v1.shutdown()  # type: ignore[no-untyped-call]
            del self.llm_v1.engine_core
            del self.llm_v1
        del self.llm
        cleanup_dist_env_and_memory()

        gc.collect()

    def run_batch(self, name: str, batch_size: int | None = None) -> OutputCollector:
        """
        Execute a benchmark batch.

        Args:
            name: Name for the batch (used in logging)
            batch_size: Override batch size if provided

        Returns:
            OutputCollector instance tracking batch metrics

        """
        batch_size = batch_size or self.settings.batch_size
        prompts = build_random_prompts(
            self.settings.prompt_len, batch_size, self.vocab_size
        )
        async_outputs = [
            self.llm.generate(prompt, self.sampling_params, request_id=f"{name}-{i}")
            for (i, prompt) in enumerate(prompts)
        ]
        collector = OutputCollector(
            async_outputs, collect_outputs=self.collect_outputs, name=name
        )
        return collector

    async def run(self) -> BenchmarkResult:
        """
        Execute the full benchmark.

        Returns:
            BenchmarkResult containing all collected metrics

        """
        start_time = time.monotonic_ns()
        logger.info("Benchmark...")

        if self.dryrun:
            logger.info("Dryrun mode, skipping benchmark.")
            return BenchmarkResult(
                benchmark_settings=self.settings,
                engine_args=todict(self.engine_args),
                # vllm_config=todict(await self.llm.get_vllm_config()),
                start_time=start_time,
                end_time=start_time,
                benchmark_metrics=[],
            )

        warmup_collector = self.run_batch("warmup")
        await warmup_collector.wait_done()

        benchmark_metrics_list: list[BatchMetrics] = []
        for i in range(self.settings.run_count):
            logger.info(f"Run {i+1}/{self.settings.run_count}...")
            benchmark_collector = self.run_batch("benchmark")
            benchmark_metrics = await benchmark_collector.wait_done()
            benchmark_metrics_list.append(benchmark_metrics)

        logger.info("Benchmark done.")
        end_time = time.monotonic_ns()

        result = BenchmarkResult(
            benchmark_settings=self.settings,
            engine_args=todict(self.engine_args),
            # vllm_config=todict(await self.llm.get_vllm_config()),
            start_time=start_time,
            end_time=end_time,
            benchmark_metrics=benchmark_metrics_list,
        )
        return result
