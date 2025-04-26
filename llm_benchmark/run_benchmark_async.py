"""Asynchronous benchmark runner for LLM performance evaluation."""

import asyncio
import datetime
import logging
import os
import sys

from llm_benchmark.benchmark_types import BenchmarkType, ModelDefinition

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
output_path = os.path.join(BASE_DIR, "results")


# "Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4",
# "Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4",
# "Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4",
# "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4",
# "Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4",

# "Qwen/Qwen2.5-1.5B-Instruct-GGUF"

models: list[ModelDefinition] = [
    ModelDefinition(
        name="Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4",
        size_b=0.494,
        bits_per_param=4,
    ),
    ModelDefinition(
        name="Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4",
        size_b=1.54,
        bits_per_param=4,
    ),
    ModelDefinition(
        name="Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4",
        size_b=3.09,
        bits_per_param=4,
    ),
    ModelDefinition(
        name="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4",
        size_b=7.62,
        bits_per_param=4,
    ),
    ModelDefinition(
        name="Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4",
        size_b=14.8,
        bits_per_param=4,
    ),
    ModelDefinition(
        name="Qwen/Qwen2.5-32B-Instruct-GPTQ-Int4",
        size_b=32.8,
        bits_per_param=4,
    ),
    ModelDefinition(
        name="Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4",
        size_b=72.7,
        bits_per_param=4,
    ),
]

context_lengths = [512, 1024, 2048, 4096, 8192, 16384]
batch_sizes = [8, 32, 128, 512, 1024]
prompt_len = 100
gpu_memory_utilization = 0.8


if __name__ == "__main__":
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["VLLM_LOGGING_LEVEL"] = "ERROR"
    from llm_benchmark.benchmark.benchmark_suite import run_all

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_results_path = os.path.join(output_path, timestamp)
    os.makedirs(output_results_path, exist_ok=True)

    try:
        results = asyncio.run(
            run_all(
                models,
                context_lengths,
                batch_sizes,
                prompt_len,
                engine_args={"gpu_memory_utilization": gpu_memory_utilization},
                output_path=output_results_path,
                benchmark_type=BenchmarkType.SAMPLED,
                complexity_limit=int(12 * 1e9 * gpu_memory_utilization),
                collect_outputs=False,
            )
        )
        logger.info("Benchmark completed successfully")
    except Exception as e:
        logger.error(f"Benchmark failed with error: {e}", exc_info=True)
        raise
