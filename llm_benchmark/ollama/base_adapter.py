"""Base Adapter for Ollama integration in LLM Benchmark."""

import logging
from abc import ABC, abstractmethod

from typing_extensions import Self

from llm_benchmark.ollama.types import ModelInfo, ModelResponse

logger = logging.getLogger(__name__)


class BaseOllamaAdapter(ABC):
    """Abstract base class for Ollama adapters."""

    def __init__(self: Self, config: OllamaAdapterConfig) -> None:
        """Initialize base adapter with common config."""
        # Common config attributes
        self.timeout: float = config.timeout or 10.0
        self.retry_attempts: int = getattr(config, "retry_attempts", 0) or 0
        self.retry_delay: float = getattr(config, "retry_delay", 1.0) or 1.0

        # Mode-specific attributes (to be set by subclasses)
        self.ollama_url: str = ""
        self.ollama_path: str = ""

        self._validate_ollama()

    @abstractmethod
    def _validate_ollama(self: Self) -> None:
        """Validate that Ollama is accessible."""
        pass

    @abstractmethod
    def list_models(self: Self) -> list[ModelInfo]:
        """List available models in Ollama."""
        pass

    @abstractmethod
    def pull_model(self: Self, model_name: str) -> None:
        """Pull (download) a model from Ollama."""
        pass

    @abstractmethod
    def unload_model(self: Self, model_name: str) -> None:
        """Unload a model from Ollama's memory."""
        pass

    @abstractmethod
    def _run_model_impl(
        self: Self,
        model_name: str,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> ModelResponse:
        pass

    def run_model(
        self: Self,
        model_name: str,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> ModelResponse:
        """Run a model with the given prompt and parameters."""
        return self._run_model_impl(
            model_name=model_name,
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )


__all__ = ["BaseOllamaAdapter"]
