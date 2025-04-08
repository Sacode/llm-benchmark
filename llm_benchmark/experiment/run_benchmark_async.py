import os
import datetime
import jsons
import asyncio


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
output_path = os.path.join(BASE_DIR, "results")

models = [
    "Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4",
    "Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4",
    # "Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4",
    # "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4",
    # "Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4",
]

context_lengths = [1024, 2048, 4096]
batch_sizes = [4, 128, 512, 1024]
prompt_len = 100

if __name__ == '__main__':
    print("Start")
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from llm_benchmark.experiment.benchmark_runner import run_all

    results = asyncio.run(
        run_all(models, context_lengths, batch_sizes, prompt_len)
    )

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(
        output_path, timestamp, f"benchmark_results.json"
    )
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(results.model_dump_json(indent=2))

    print(f"Saved results to {output_file}")
