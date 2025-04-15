import logging
import time

import torch
from vllm import AsyncEngineArgs, SamplingParams, TokensPrompt
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.v1.engine.async_llm import AsyncLLM

from llm_benchmark.benchmark.benchmark_types import (
    BatchMetrics,
    BenchmarkResult,
    BenchmarkSettings,
)
from llm_benchmark.benchmark.output_collector import OutputCollector

logger: logging.Logger = logging.getLogger(__name__)


def build_random_prompts(prompt_len: int, batch_size: int, vocab_size: int):
    prompts = [TokensPrompt(prompt_token_ids=torch.randint(vocab_size, size=(prompt_len, )).tolist())
               for _ in range(batch_size)]
    return prompts


class Benchmark:
    def __init__(self, settings: BenchmarkSettings, engine_args: AsyncEngineArgs, collect_outputs: bool = False):
        self.settings = settings
        self.engine_args = engine_args
        self.collect_outputs = collect_outputs

    async def __aenter__(self):
        self.llm = AsyncLLM.from_engine_args(self.engine_args)
        self.async_llm_engine: AsyncLLMEngine | None = self.llm if isinstance(
            self.llm, AsyncLLMEngine) else None
        self.async_llm: AsyncLLM | None = self.llm if isinstance(
            self.llm, AsyncLLM) else None
        self.sampling_params = SamplingParams(
            max_tokens=self.settings.context_length - self.settings.prompt_len, temperature=2, stop=[]
        )
        tokenizer = await self.llm.get_tokenizer()
        self.vocab_size = tokenizer.vocab_size
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        cleanup_dist_env_and_memory()
        if self.async_llm:
            self.async_llm.shutdown()
            del self.async_llm.engine_core
            del self.async_llm
        if self.async_llm_engine:
            del self.async_llm_engine.engine.model_executor
            del self.async_llm_engine
        del self.llm
        import gc
        gc.collect()

    def run_batch(self, name: str, batch_size: int | None = None) -> OutputCollector:
        batch_size = batch_size or self.settings.batch_size
        prompts = build_random_prompts(
            self.settings.prompt_len, batch_size, self.vocab_size)
        logger.info(f"{name}: Running with batch size {batch_size}...")
        async_outputs = [
            self.llm.generate(prompt, self.sampling_params,
                              request_id=f"{name}-{i}")
            for (i, prompt) in enumerate(prompts)
        ]
        logger.info(f"{name}: Generating...")
        collector = OutputCollector(
            async_outputs, collect_outputs=self.collect_outputs, name=name
        )
        return collector

    async def run(self) -> BenchmarkResult:
        start_time = time.monotonic_ns()
        logger.info("Benchmark...")
        benchmark_collector = self.run_batch("benchmark")
        benchmark_result = await benchmark_collector.wait_done()
        logger.info("Benchmark done.")
        end_time = time.monotonic_ns()

        benchmark_metrics = BatchMetrics(
            start_time=benchmark_collector.start_time,
            first_token_time=benchmark_collector.first_token_time,
            end_time=benchmark_collector.end_time,
            outputs=benchmark_result,
        )
        result = BenchmarkResult(
            benchmark_settings=self.settings,
            engine_args=self.engine_args,
            start_time=start_time,
            end_time=end_time,
            benchmark=benchmark_metrics,
        )
        return result