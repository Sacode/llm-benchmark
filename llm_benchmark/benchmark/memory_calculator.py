"""Memory calculation utilities for LLM benchmark planning."""

from llm_benchmark.benchmark_types import ModelDefinition

MODEL_MEMORY_FACTOR = 1.3
KVCACHE_MODEL_SIZE_EXPONENT = 2 / 3
KVCACHE_MEMORY_FACTOR = 0.0875


def calc_model_memory(model: ModelDefinition) -> int:
    """
    Calculate the memory required for the model parameters.

    Args:
        model (ModelDefinition): The model definition containing size and
            quantization info.

    Returns:
        int: Estimated memory usage in bytes.

    """
    model_size = model.size_b * 1e9
    bits_per_param = (
        model.quantization_bits if model.quantization_bits else model.bits_per_param
    )
    model_bytes_per_param = bits_per_param / 8
    model_memory = model_size * model_bytes_per_param * MODEL_MEMORY_FACTOR
    return int(model_memory)


def calc_working_memory(
    model: ModelDefinition,
    kvcache_bits_per_param: int,
    context_length: int,
    batch_size: int,
) -> int:
    """
    Calculate the working memory required for the key-value cache during inference.

    Args:
        model (ModelDefinition): The model definition.
        kvcache_bits_per_param (int): Bits per parameter for the kv-cache.
        context_length (int): The context length (sequence length).
        batch_size (int): The batch size.

    Returns:
        int: Estimated working memory usage in bytes.

    """
    model_size = model.size_b * 1e9
    context_memory = batch_size * context_length * kvcache_bits_per_param / 8
    kvcache_model_size_factor = model_size**KVCACHE_MODEL_SIZE_EXPONENT
    working_memory = KVCACHE_MEMORY_FACTOR * context_memory * kvcache_model_size_factor
    return int(working_memory)


def calc_memory(
    model: ModelDefinition,
    kvcache_bits_per_param: int,
    context_length: int,
    batch_size: int,
) -> int:
    """Calculate the memory usage."""
    model_memory = calc_model_memory(model)
    working_memory = calc_working_memory(
        model, kvcache_bits_per_param, context_length, batch_size
    )
    memory = model_memory + working_memory

    return int(memory)
