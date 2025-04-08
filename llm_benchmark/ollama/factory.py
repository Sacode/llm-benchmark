"""Ollama Adapter Factory for LLM Benchmark."""

import logging

from llm_benchmark.ollama.api_adapter import OllamaAPIAdapter
from llm_benchmark.ollama.base_adapter import BaseOllamaAdapter
from llm_benchmark.ollama.cli_adapter import OllamaCLIAdapter
from llm_benchmark.ollama.exceptions import OllamaError
from llm_benchmark.ollama.mock_adapter import MockOllamaAdapter
from llm_benchmark.ollama.types import AdapterMode, OllamaAdapterConfig

logger = logging.getLogger(__name__)


def create_ollama_adapter(
    config: OllamaAdapterConfig,
) -> BaseOllamaAdapter:
    """
    Create an Ollama adapter implementation.

    Args:
    ----
        config: Configuration for the Ollama adapter.

    Returns:
    -------
        An instance of the appropriate Ollama adapter.

    """
    # Log the adapter creation attempt
    logger.info(f"Creating Ollama adapter with mode: {config.mode}")
    logger.debug(f"Adapter configuration: {config}")

    try:
        adapter_instance: BaseOllamaAdapter
        # Create adapter instance based on mode
        if config.mode == AdapterMode.MOCK:
            adapter_instance = MockOllamaAdapter(config=config)
        elif config.mode == AdapterMode.CLI:
            adapter_instance = OllamaCLIAdapter(config=config)
        elif config.mode == AdapterMode.API:
            adapter_instance = OllamaAPIAdapter(config=config)
        else:
            supported_modes = ", ".join([mode.value for mode in AdapterMode])
            error_msg = (
                f"Unsupported Ollama adapter mode: {config.mode}. "
                f"Supported modes: {supported_modes}"
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

        logger.info(f"Successfully created {config.mode} Ollama adapter")
        return adapter_instance

    except OllamaError as e:
        error_msg = f"Failed to create Ollama adapter in {config.mode} mode"
        logger.error(f"{error_msg}: {e}")
        # Re-raise with additional context
        raise OllamaError(
            message=error_msg,
            endpoint=getattr(e, "endpoint", None),
            model_name=getattr(e, "model_name", None),
            reason=str(e),
        ) from e
    except Exception as e:
        # Catch any other unexpected errors
        error_msg = f"Unexpected error creating {config.mode} adapter"
        logger.error(f"{error_msg}: {e}", exc_info=True)
        raise OllamaError(message=error_msg, reason=str(e)) from e


__all__ = ["create_ollama_adapter"]
