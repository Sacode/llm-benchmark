import asyncio
import time
import jsons
import torch
from typing import List, AsyncGenerator, Optional
from vllm import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM, RequestOutput
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.config import VllmConfig
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
from collect_env import get_env_info
from llm_benchmark.experiment.experiment_types import (
    BenchmarkSettings,
    OutputMetrics,
    BatchMetrics,
    BenchmarkResult,
    BenchmarkSuiteResult,
)


def build_random_prompts(prompt_len: int, batch_size: int, vocab_size: int):
    from vllm import TokensPrompt
    prompts = [TokensPrompt(prompt_token_ids=torch.randint(vocab_size, size=(prompt_len, )).tolist())
               for _ in range(batch_size)]
    return prompts


class OutputCollector:
    def __init__(
        self,
        async_outputs: List[AsyncGenerator[RequestOutput, None]],
        collect_outputs: bool = False,
        name: str = "Unknown"
    ):
        self.start_time: int = time.monotonic_ns()
        self.first_token_time: int | None = None
        self.end_time: int | None = None
        self._async_outputs = async_outputs
        self._collect_outputs = collect_outputs
        self._name = name
        self._outputs: List[OutputMetrics] = []
        self._first_done = False
        self._first = asyncio.get_running_loop().create_future()
        self._done = self._start_collect()

    async def wait_first(self) -> OutputMetrics:
        print(f"{self._name}: Waiting for first token...")
        await self._first
        self.first_token_time = time.monotonic_ns()
        print(f"{self._name}: First token received.")
        return self._first.result()

    async def wait_done(self) -> List[OutputMetrics]:
        print(f"{self._name}: Waiting for all tokens...")
        metrics = await self._done
        print(f"{self._name}: All tokens received.")
        return metrics

    async def _collect_response(self, response: AsyncGenerator[RequestOutput, None]):
        async for item in response:
            output_metrics = OutputMetrics.from_request_output(
                item, time.monotonic_ns())
            if not self._first_done:
                self._first_done = True
                self._first.set_result(output_metrics)
            if self._collect_outputs:
                self._outputs.append(output_metrics)

    async def _wait_collection_done(self, tasks: List[asyncio.Task]):
        await asyncio.gather(*tasks)
        self.end_time = time.monotonic_ns()
        print(f"{self._name}: All collection tasks done.")
        return self._outputs

    def _start_collect(self):
        tasks = [asyncio.create_task(self._collect_response(response))
                 for response in self._async_outputs]
        print(f"{self._name}: Collection tasks started.")
        return asyncio.create_task(self._wait_collection_done(tasks))


class Benchmark:
    def __init__(self, settings: BenchmarkSettings, engine_args: AsyncEngineArgs):
        self.settings = settings
        self.engine_args = engine_args

    async def __aenter__(self):
        self.llm = AsyncLLM.from_engine_args(self.engine_args)
        self.async_llm_engine: Optional[AsyncLLMEngine] = self.llm if isinstance(
            self.llm, AsyncLLMEngine) else None
        self.async_llm: Optional[AsyncLLM] = self.llm if isinstance(
            self.llm, AsyncLLM) else None
        from vllm import SamplingParams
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

    def run_batch(self, name: str, batch_size: Optional[int] = None) -> OutputCollector:
        batch_size = batch_size or self.settings.batch_size
        prompts = build_random_prompts(
            self.settings.prompt_len, batch_size, self.vocab_size)
        print(f"{name}: Running with batch size {batch_size}...")
        async_outputs = [
            self.llm.generate(prompt, self.sampling_params,
                              request_id=f"{name}-{i}")
            for (i, prompt) in enumerate(prompts)
        ]
        print(f"{name}: Generating...")
        collector = OutputCollector(
            async_outputs, collect_outputs=self.settings.collect_outputs, name=name
        )
        return collector

    async def run(self) -> BenchmarkResult:
        start_time = time.monotonic_ns()
        # warmup
        print("Warmup...")
        warmup_collector = self.run_batch("warmup")
        await warmup_collector.wait_first()
        # benchmark
        print("Benchmark...")
        benchmark_collector = self.run_batch("benchmark")
        await benchmark_collector.wait_first()
        # cooldown
        print("Cooldown...")
        cooldown_collector = self.run_batch("cooldown")
        await cooldown_collector.wait_first()

        warmup_result = await warmup_collector.wait_done()
        print("Warmup done.")
        benchmark_result = await benchmark_collector.wait_done()
        print("Benchmark done.")
        cooldown_result = await cooldown_collector.wait_done()
        print("Cooldown done.")

        end_time = time.monotonic_ns()

        warmup_metrics = BatchMetrics(
            start_time=warmup_collector.start_time,
            first_token_time=warmup_collector.first_token_time,
            end_time=warmup_collector.end_time,
            outputs=warmup_result,
        )
        benchmark_metrics = BatchMetrics(
            start_time=benchmark_collector.start_time,
            first_token_time=benchmark_collector.first_token_time,
            end_time=benchmark_collector.end_time,
            outputs=benchmark_result,
        )
        cooldown_metrics = BatchMetrics(
            start_time=cooldown_collector.start_time,
            first_token_time=cooldown_collector.first_token_time,
            end_time=cooldown_collector.end_time,
            outputs=cooldown_result,
        )
        result = BenchmarkResult(
            benchmark_settings=self.settings,
            engine_args=self.engine_args,
            start_time=start_time,
            end_time=end_time,
            warmup=warmup_metrics,
            benchmark=benchmark_metrics,
            cooldown=cooldown_metrics,
        )
        return result


async def run_all(models, context_lengths, batch_sizes, prompt_len) -> BenchmarkSuiteResult:
    print("Benchmarking suite...")
    env_info = get_env_info()

    results: BenchmarkSuiteResult = BenchmarkSuiteResult(
        env_info=env_info,
        benchmark_results=[],
    )

    import os
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(BASE_DIR, "results")

    for model in models:
        for context_length in context_lengths:
            for batch_size in batch_sizes:
                engine_args = AsyncEngineArgs(
                    model=model,
                    max_num_seqs=batch_size,
                    gpu_memory_utilization=0.8,
                    max_model_len=context_length,
                    enforce_eager=True,
                )
                benchmark_settings = BenchmarkSettings(
                    prompt_len=prompt_len,
                    context_length=context_length,
                    batch_size=batch_size,
                    collect_outputs=False,
                )

                print(
                    f"Running benchmark for model {model}, context length {context_length}, batch size {batch_size}..."
                )
                async with Benchmark(benchmark_settings, engine_args) as benchmark:
                    try:
                        result = await benchmark.run()
                    except (KeyboardInterrupt, asyncio.CancelledError):
                        print("Benchmark interrupted.")
                        raise
                    except BaseException as e:
                        print(
                            f"Error running benchmark for model {model}, context length {context_length}, batch size {batch_size}:\n{e}"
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
                output_file = os.path.join(
                    output_path, "benchmark_results.json")

                with open(output_file, "w", encoding="utf-8") as f:
                    f.write(results.model_dump_json(indent=2))
    return results
