import gc
import time
import json
import os
import asyncio
from typing import AsyncGenerator
import torch
import yaml
from vllm import LLM, AsyncEngineArgs, AsyncLLMEngine, PromptType, RequestOutput, SamplingParams, TokensPrompt
from vllm.config import SupportsMetricsInfo, VllmConfig
from vllm.v1.metrics.loggers import StatLoggerBase, SchedulerStats, PrefixCachingMetrics, SpecDecodingMetrics, IterationStats


def to_serializable(obj):
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_serializable(i) for i in obj]
    elif hasattr(obj, "__dict__"):
        return to_serializable(vars(obj))
    else:
        return obj


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

os.environ["HF_HOME"] = os.path.join(BASE_DIR, "hf_home")
os.environ["VLLM_CACHE_ROOT"] = os.path.join(BASE_DIR, "vllm_cache")
os.environ["VLLM_CONFIG_ROOT"] = os.path.join(BASE_DIR, "vllm_config")

prompt_path = os.path.join(BASE_DIR, "prompt.yaml")
output_path = os.path.join(
    BASE_DIR, "results", "benchmark_results.json")

with open(prompt_path, "r", encoding="utf-8") as f:
    prompt_data = yaml.safe_load(f)
PROMPT = prompt_data["prompt"]
MAX_TOKENS = 50

models = [
    "Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4",
    # "Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4",
    # "Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4",
    # "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4",
    # "Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4",
]

# context_lengths = [128, 512, 1024]
# batch_sizes = [1, 8, 32]
context_lengths = [1024]
batch_sizes = [2]
prompt_len = 64


class StatLogger(StatLoggerBase):

    stats_list = []

    def record(self, scheduler_stats: SchedulerStats,
               iteration_stats: IterationStats | None):

        self.stats_list.append({
            "scheduler_stats": scheduler_stats,
            "iteration_stats": iteration_stats,
        })


def create_prompts(prompt_len: int, batch_size: int, vocab_size: int) -> list:
    prompts = [torch.randint(vocab_size, size=(prompt_len)).tolist()
               for i in range(batch_size)]
    return prompts


results = []

for model in models:
    for context_length in context_lengths:
        for batch_size in batch_sizes:
            # Initialize LLM with model and context length
            # engine_args = AsyncEngineArgs(
            #     model=model,
            #     max_num_seqs=batch_size,
            #     gpu_memory_utilization=0.9,
            #     max_model_len=context_length,
            #     enforce_eager=True,
            # )
            # llm = AsyncLLMEngine.from_engine_args(engine_args)
            llm = LLM(
                model=model,
                max_num_seqs=batch_size,
                gpu_memory_utilization=0.9,
                max_model_len=context_length,
                enforce_eager=True,
            )

            # logger = StatLogger()

            # llm.llm_engine.stat_loggers["logger"] = logger

            prompts = [PROMPT] * batch_size
            sampling_params = SamplingParams(
                max_tokens=MAX_TOKENS, temperature=2, stop=[]
            )

            vocab_size = llm.get_tokenizer().vocab_size
            prompt_token_ids = torch.randint(vocab_size,
                                             size=(prompt_len, )).tolist()

            start_time = time.perf_counter()

            # async def process_outputs(outputs: AsyncGenerator[RequestOutput, None]):
            #     async for output in outputs:
            #         results.append(
            #             {"output": output, "time": time.perf_counter() - start_time})

            # outputs = llm.generate(
            #     prompts, sampling_params, request_id="benchmark")

            for (i, p) in enumerate(prompts):
                llm.llm_engine.add_request(
                    request_id=f"{i}",
                    prompt=TokensPrompt(prompt_token_ids=prompt_token_ids),
                    params=sampling_params)

            while llm.llm_engine.has_unfinished_requests():
                step_outputs = llm.llm_engine.step()
                for output in step_outputs:
                    if output.finished:
                        results.append({
                            "output": output,
                            "time": time.perf_counter() - start_time
                        })

            # asyncio.run(process_outputs(outputs))

            # results = logger.stats_list

            llm.sleep(2)
            del llm
            gc.collect()

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(to_serializable(results), f, indent=2)
print(f"Saved results to {output_path}")
