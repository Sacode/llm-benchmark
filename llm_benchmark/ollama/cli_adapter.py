"""Ollama CLI adapter implementation."""

import logging
import shutil
import time
from typing import cast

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
from llm_benchmark.ollama.utils import (
    execute_cli_command,
    format_error,
    parse_cli_json_output,
)

logger = logging.getLogger(__name__)


class OllamaCLIAdapter(BaseOllamaAdapter):
    """Adapter implementation using the Ollama CLI."""

    ollama_path: str
    timeout: float
    retry_attempts: int
    retry_delay: float
    env_vars: dict[str, str]
    capture_stderr: bool
    config: OllamaAdapterConfig

    def __init__(self: Self, config: OllamaAdapterConfig) -> None:
        """Initialize CLI adapter."""
        try:
            self.config = config
            self.ollama_path = (
                shutil.which(config.ollama_path or "ollama")
                or config.ollama_path
                or "ollama"
            )
            self.env_vars = getattr(config, "env_vars", {}) or {}
            self.capture_stderr = getattr(config, "capture_stderr", True)

            super().__init__(config)

            logger.debug(
                "OllamaCLIAdapter initialized with path: %s, timeout: %s",
                self.ollama_path,
                self.timeout,
            )
        except ValidationError as e:
            raise ValueError(f"Invalid CLI adapter configuration: {e}") from e

    def _validate_ollama(self: Self) -> None:
        """Validate that Ollama CLI is accessible."""
        result = execute_cli_command(
            [self.ollama_path, "list"],
            error_message=(
                "Ollama not found or not accessible. Please ensure Ollama is installed."
            ),
            endpoint=self.ollama_path,
            timeout=self.timeout,
            env=self.env_vars,
            capture_stderr=self.capture_stderr,
        )
        logger.debug(f"Ollama CLI validation successful: {result.stdout}")

    def list_models(self: Self) -> list[ModelInfo]:
        """List models via CLI."""

        def _list() -> list[ModelInfo]:
            result = execute_cli_command(
                [self.ollama_path, "list", "--json"],
                error_message="Failed to list models via CLI",
                endpoint=self.ollama_path,
                timeout=self.timeout,
                env=self.env_vars,
                capture_stderr=self.capture_stderr,
            )

            json_data = cast(
                list[dict[str, object]],
                parse_cli_json_output(
                    result,
                    error_message="Failed to parse models list output",
                    multi_json=True,
                ),
            )
            return [ModelInfo(**model_data) for model_data in json_data]

        return retry_operation(
            operation=_list,
            max_attempts=self.retry_attempts + 1,
            retry_delay=self.retry_delay,
            operation_name="list models",
        )

    def pull_model(self: Self, model_name: str) -> None:
        """Pull model via CLI."""

        def _pull() -> None:
            execute_cli_command(
                [self.ollama_path, "pull", model_name],
                model_name=model_name,
                error_message="Failed to pull model",
                capture_output=False,
                timeout=self.timeout,
                env=self.env_vars,
                capture_stderr=self.capture_stderr,
            )
            logger.info(f"Successfully pulled model: {model_name}")

        retry_operation(
            operation=_pull,
            max_attempts=self.retry_attempts + 1,
            retry_delay=self.retry_delay,
            operation_name=f"pull model {model_name}",
            model_name=model_name,
        )

    def unload_model(self: Self, model_name: str) -> None:
        """Unload model via CLI."""

        def _unload() -> None:
            execute_cli_command(
                [self.ollama_path, "rm", model_name],
                model_name=model_name,
                error_message="Failed to unload model",
                capture_output=False,
                timeout=self.timeout,
                env=self.env_vars,
                capture_stderr=self.capture_stderr,
            )
            logger.info(f"Successfully unloaded model: {model_name}")

        retry_operation(
            operation=_unload,
            max_attempts=self.retry_attempts + 1,
            retry_delay=self.retry_delay,
            operation_name=f"unload model {model_name}",
            model_name=model_name,
        )

    def _run_model_impl(
        self: Self,
        model_name: str,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> ModelResponse:
        """Implement model execution via CLI."""
        cmd = [self.ollama_path, "run", model_name, "--json"]

        if system_prompt:
            cmd.extend(["--system", system_prompt])

        cmd.extend(["--temperature", str(temperature)])

        if max_tokens:
            cmd.extend(["--num-predict", str(max_tokens)])

        # Add any additional CLI parameters from config
        cli_params = self.config.cli_params
        for key, value in cli_params.items():
            if isinstance(value, bool) and value:
                # For boolean flags that are True, just add the flag
                cmd.append(f"--{key}")
            elif not isinstance(value, bool):
                # For other parameters, add the key and value
                cmd.extend([f"--{key}", str(value)])

        # Implement retry logic
        attempts = 0
        max_attempts = self.retry_attempts + 1  # +1 for the initial attempt

        while attempts < max_attempts:
            try:
                result = execute_cli_command(
                    cmd,
                    model_name=model_name,
                    error_message="Failed to run model",
                    input_text=prompt,
                    timeout=self.timeout,
                    env=self.env_vars,
                    capture_stderr=self.capture_stderr,
                )

                responses = cast(
                    list[dict[str, object]],
                    parse_cli_json_output(
                        result,
                        error_message="Failed to parse model response",
                        model_name=model_name,
                        multi_json=True,
                    ),
                )

                if not responses:
                    raise format_error(
                        "No response received from model", model_name=model_name
                    )

                final_response = responses[-1]
                message_data = final_response.get("message")
                message = (
                    Message(**message_data) if isinstance(message_data, dict) else None
                )
                return ModelResponse(
                    **final_response,
                    message=message,
                    other_metadata=final_response,
                )

            except OllamaError as e:
                attempts += 1
                if attempts >= max_attempts:
                    # All retry attempts failed, re-raise the exception
                    logger.error(
                        f"Failed to run model {model_name} after {attempts} attempts: "
                        f"{e}"
                    )
                    raise

                # Log retry attempt
                logger.warning(
                    f"Attempt {attempts}/{self.retry_attempts} to run model "
                    f"{model_name} "
                    f"failed: {e}. "
                    f"Retrying in {self.retry_delay} seconds..."
                )
                time.sleep(self.retry_delay)

        raise OllamaError(f"Failed to run model {model_name} after {attempts} attempts")
