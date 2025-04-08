"""Ollama HTTP API adapter implementation."""

import logging

import ollama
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


class OllamaAPIAdapter(BaseOllamaAdapter):
    """Adapter implementation using the Ollama HTTP API."""

    def __init__(self: Self, config: OllamaAdapterConfig) -> None:
        """Initialize API adapter."""
        try:
            self.config = config
            self.ollama_url = config.ollama_url or "http://localhost:11434"
            self.headers = getattr(config, "headers", {}) or {}
            self.verify_ssl = getattr(config, "verify_ssl", True)

            self.client = ollama.Client(
                host=self.ollama_url,
                headers=self.headers,
            )

            super().__init__(config)

            logger.debug(
                "OllamaAPIAdapter initialized with URL: %s, timeout: %s",
                self.ollama_url,
                self.timeout,
            )
        except ValidationError as e:
            raise ValueError(f"Invalid API adapter configuration: {e}") from e

    def _validate_ollama(self: Self) -> None:
        """Validate that Ollama API is accessible."""
        try:
            response = self.client.list()
            _ = response.get("models", [])
            logger.debug("Ollama API validation successful via SDK")
        except Exception as e:
            raise OllamaError(
                "Ollama API not accessible. Please ensure Ollama service is running."
            ) from e

    def list_models(self: Self) -> list[ModelInfo]:
        """List available models via the SDK."""
        try:
            response = self.client.list()
        except Exception as e:
            raise OllamaError("Failed to list models via SDK") from e

        models = [
            ModelInfo(
                name=m.get("name", ""),
                size=m.get("size", ""),
                modified=m.get("modified", ""),
                modified_at=m.get("modified_at", ""),
                model=m.get("model", ""),
                digest=m.get("digest", ""),
            )
            for m in response.get("models", [])
        ]
        return models

    def pull_model(self: Self, model_name: str) -> None:
        """Pull model via SDK."""

        def _pull() -> None:
            for progress in self.client.pull(model_name):
                logger.debug(f"Pull progress: {progress}")
            logger.info(f"Successfully pulled model: {model_name}")

        retry_operation(
            operation=_pull,
            max_attempts=self.retry_attempts + 1,
            retry_delay=self.retry_delay,
            operation_name=f"pull model {model_name}",
            model_name=model_name,
        )

    def unload_model(self: Self, model_name: str) -> None:
        """Unload a model via the SDK."""
        try:
            self.client.delete(model_name)
            logger.info(f"Successfully unloaded model: {model_name}")
        except Exception as e:
            raise OllamaError(f"Failed to unload model {model_name}") from e

    def _run_model_impl(
        self: Self,
        model_name: str,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> ModelResponse:
        """Run model via chat API."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        options = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        # Merge model params into options
        for key, value in self.config.model_params.items():
            if key not in options and isinstance(
                value, (int, float, str, bool, list, dict, type(None))
            ):
                options[key] = (
                    float(value) if isinstance(value, (float, int)) else value
                )

        def _run() -> ModelResponse:
            response_data = self.client.chat(
                model=model_name,
                messages=messages,
                stream=False,
                options=options,
            )
            message_data = response_data.get("message")
            message = Message(**message_data) if message_data else None

            return ModelResponse(
                model=model_name,
                created_at=response_data.get("created_at", ""),
                response=message.content if message else "",
                done=True,
                context=response_data.get("context", []),
                total_duration=response_data.get("total_duration", 0),
                load_duration=response_data.get("load_duration", 0),
                prompt_eval_count=response_data.get("prompt_eval_count", 0),
                prompt_eval_duration=response_data.get("prompt_eval_duration", 0),
                eval_count=response_data.get("eval_count", 0),
                eval_duration=response_data.get("eval_duration", 0),
                message=message,
                other_metadata=response_data,
            )

        return retry_operation(
            operation=_run,
            max_attempts=self.retry_attempts + 1,
            retry_delay=self.retry_delay,
            operation_name=f"run model {model_name}",
            model_name=model_name,
        )
