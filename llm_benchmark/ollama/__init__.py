"""Ollama Adapter Interface for LLM Benchmark."""

from llm_benchmark.ollama.base_adapter import BaseOllamaAdapter
from llm_benchmark.ollama.exceptions import OllamaError
from llm_benchmark.ollama.factory import create_ollama_adapter
from llm_benchmark.ollama.types import AdapterMode, ModelInfo, ModelResponse

__all__ = [
    "AdapterMode",
    "BaseOllamaAdapter",
    "ModelInfo",
    "ModelResponse",
    "OllamaError",
    "create_ollama_adapter",
]
