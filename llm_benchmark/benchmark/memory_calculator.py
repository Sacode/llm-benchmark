"""Memory calculation utilities for LLM benchmark planning."""

from llm_benchmark.benchmark_types import ModelDefinition

MODEL_MEMORY_FACTOR = 1.3
KVCACHE_MODEL_SIZE_EXPONENT = 2 / 3
KVCACHE_MEMORY_FACTOR = 0.0875


def calc_memory(model: ModelDefinition, context_length: int, batch_size: int) -> int:
    """Calculate the memory usage."""
    model_size = model.size_b * 1e9
    model_bytes_per_param = model.bits_per_param / 8
    kvcache_bytes_per_param = 2

    model_memory = model_size * model_bytes_per_param * MODEL_MEMORY_FACTOR
    context_memory = batch_size * context_length * kvcache_bytes_per_param
    kvcache_model_size_factor = model_size**KVCACHE_MODEL_SIZE_EXPONENT
    working_memory = KVCACHE_MEMORY_FACTOR * context_memory * kvcache_model_size_factor
    memory = model_memory + working_memory

    return int(memory)
