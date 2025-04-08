"""Mock Ollama Adapter for testing."""

import logging
import time

from pydantic import ValidationError
from typing_extensions import Self

from llm_benchmark.ollama.base_adapter import BaseOllamaAdapter
from llm_benchmark.ollama.exceptions import OllamaError
from llm_benchmark.ollama.types import (
    Message,
    ModelInfo,
    ModelResponse,
    OllamaAdapterConfig,
)

logger = logging.getLogger(__name__)


class MockOllamaAdapter(BaseOllamaAdapter):
    """Mock Adapter implementation for Ollama."""

    timeout: float
    response_delay: float
    ollama_path: str
    _available_models: set[str]
    _downloaded_models: set[str]

    def __init__(self: Self, config: OllamaAdapterConfig) -> None:
        """Initialize the MockOllamaAdapter."""
        try:
            # Set timeout from config
            self.timeout: float = config.timeout or 10

            # Get available models from config or use defaults
            available_models = getattr(
                config,
                "available_models",
                [
                    "llama2:7b",
                    "llama2:13b",
                    "llama2:70b",
                ],
            )

            # Get downloaded models from config or use empty set
            downloaded_models = getattr(config, "downloaded_models", [])

            # Get response delay from config or use default
            self.response_delay: float = getattr(config, "response_delay", 0.5)

            # Set ollama path from config
            self.ollama_path: str = config.ollama_path or "ollama"
            # Store the config

            self._available_models: set[str] = set(available_models)
            self._downloaded_models: set[str] = set(downloaded_models)

            logger.debug(
                (
                    "MockOllamaAdapter initialized with available models: %s, "
                    "downloaded models: %s"
                ),
                self._available_models,
                self._downloaded_models,
            )
            super().__init__()

        except ValidationError as e:
            # In Pydantic V2, ValidationError has a different structure
            raise ValueError(f"Invalid Mock adapter configuration: {e}") from e

    def _validate_ollama(self: Self) -> None:
        """Mock validation that always succeeds."""
        logger.debug("Mock Ollama validation successful")

    def list_models(self: Self) -> list[ModelInfo]:
        """List downloaded mock models."""
        # Simulate processing delay
        time.sleep(self.response_delay)

        models = []
        downloaded_sorted = sorted(self._downloaded_models)
        for model_name in downloaded_sorted:
            # For known data with fixed values,
            # direct instantiation is still appropriate
            models.append(
                ModelInfo(
                    name=model_name,
                    size="1.0GB",
                    modified="2023-01-01T00:00:00Z",
                    modified_at="2023-01-01T00:00:00Z",
                    model=model_name,
                    digest="sha256:mock",
                )
            )
        return models

    def pull_model(self: Self, model_name: str) -> None:
        """Pull a mock model."""
        # Simulate processing delay
        time.sleep(self.response_delay * 2)

        if model_name not in self._available_models:
            raise OllamaError(
                message="Model not found in registry",
                model_name=model_name,
                endpoint="mock://pull",
                reason="Model not available in mock registry",
            )

        self._downloaded_models.add(model_name)
        logger.debug(f"Mock model pulled: {model_name}")

    def unload_model(self: Self, model_name: str) -> None:
        """Unload a mock model."""
        # Simulate processing delay
        time.sleep(self.response_delay)

        if model_name not in self._downloaded_models:
            raise OllamaError(
                message="Model not found",
                model_name=model_name,
                endpoint="mock://unload",
                reason="Model not downloaded",
            )

        self._downloaded_models.remove(model_name)
        logger.debug(f"Mock model unloaded: {model_name}")

    def _run_model_impl(
        self: Self,
        model_name: str,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> ModelResponse:
        """Run a mock model."""
        # Simulate processing delay
        time.sleep(self.response_delay * 3)

        if model_name not in self._downloaded_models:
            raise OllamaError(
                message="Model not found",
                model_name=model_name,
                endpoint="mock://run",
                reason="Model not downloaded",
            )

        # Generate a mock response based on the prompt
        response_text = f"Mock response to: {prompt}"
        if system_prompt:
            response_text = f"[System: {system_prompt}] {response_text}"

        # Adjust response based on temperature
        if temperature > 0.5:
            response_text += " (with high creativity)"
        else:
            response_text += " (with low creativity)"

        # Adjust response based on max_tokens
        if max_tokens is not None:
            response_text = response_text[: max_tokens * 4]  # Rough approximation

        logger.debug(f"Mock model run: {model_name}, prompt: {prompt[:50]}...")

        # Create a mock response
        # For known data with fixed values, direct instantiation is still appropriate
        return ModelResponse(
            model=model_name,
            created_at="2023-01-01T00:00:00Z",
            response=response_text,
            done=True,
            context=[1, 2, 3],  # Mock context
            total_duration=self.response_delay * 3,
            load_duration=self.response_delay,
            prompt_eval_duration=self.response_delay,
            eval_duration=self.response_delay,
            prompt_eval_count=len(prompt),
            eval_count=len(response_text),
            message=Message(role="assistant", content=response_text),
            other_metadata={},
        )
