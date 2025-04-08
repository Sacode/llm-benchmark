"""
Model Manager for LLM Benchmark.
Manages different sized LLM models for benchmarking.
"""

import logging
import re

import yaml
from typing_extensions import Self

from llm_benchmark.config import ProfileConfig
from llm_benchmark.ollama.types import ModelInfo, ModelResponse, OllamaAdapterConfig

from llm_benchmark.ollama.factory import create_ollama_adapter

logger = logging.getLogger(__name__)


class ModelManager:
    """Manages LLM models for benchmarking. Handles model lifecycle and metadata."""

    def __init__(
        self: Self,
        ollama_config: OllamaAdapterConfig | None = None,
        use_mock: bool = False,
    ) -> None:
        """Initialize ModelManager with optional Ollama config."""
        from llm_benchmark.ollama.base_adapter import BaseOllamaAdapter

        if ollama_config is None:
            ollama_config = OllamaAdapterConfig()

        if use_mock:
            ollama_config.mode = "mock"

        self.ollama_interface: BaseOllamaAdapter = create_ollama_adapter(ollama_config)
        if use_mock:
            logger.info("Using mock Ollama adapter for testing")
        self.loaded_models: set[str] = set()
        logger.debug("ModelManager initialized")

    @classmethod
    def from_dict(cls, config_dict: dict[str, str], use_mock: bool = False) -> Self:
        config = OllamaAdapterConfig(
            mode="mock" if use_mock else config_dict.get("mode", "cli"),
            ollama_path=config_dict.get("path", "ollama"),
            ollama_url=config_dict.get("url", "http://localhost:11434/api"),
        )
        return cls(ollama_config=config, use_mock=use_mock)

    def list_models(self: Self) -> list[ModelInfo]:
        """List available models from Ollama."""
        return self.ollama_interface.list_models()

    def get_models_to_benchmark(
        self: Self, family_prefixes: list[str] | None = None
    ) -> list[str]:
        """Get models to benchmark, optionally filtered by family prefixes."""
        models = self.list_models()
        if not family_prefixes:
            return [model.name for model in models if model.name is not None]
        return self._filter_models_by_prefixes(models, family_prefixes)

    def _filter_models_by_prefixes(
        self, models: list[ModelInfo], prefixes: list[str]
    ) -> list[str]:
        """Shared helper for filtering models by name prefixes."""
        return [
            model.name
            for model in models
            if model.name and any(model.name.startswith(p) for p in prefixes)
        ]

    def load_model(self: Self, model_name: str) -> ModelInfo:
        """Load a model for benchmarking."""
        logger.info(f"Loading model: {model_name}")
        model_info = self.get_model_info(model_name)

        if not model_info:
            self.ollama_interface.pull_model(model_name)
            model_info = self.get_model_info(model_name)
            if not model_info:
                raise RuntimeError(f"Failed to load model: {model_name}")

        self.loaded_models.add(model_name)
        return model_info

    def unload_model(self: Self, model_name: str) -> None:
        """Unload a model after benchmarking."""
        logger.info(f"Unloading model: {model_name}")
        if model_name in self.loaded_models:
            self.ollama_interface.unload_model(model_name)
            self.loaded_models.remove(model_name)
        else:
            logger.warning(f"Model {model_name} was not marked as loaded")

    def run_model(
        self: Self,
        model_name: str,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> ModelResponse:
        """Run a model with a prompt and return the response."""
        return self.ollama_interface.run_model(
            model_name=model_name,
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def get_model_info(self: Self, model_name: str) -> ModelInfo | None:
        """Get information about a specific model."""
        return next(
            (model for model in self.list_models() if model.name == model_name), None
        )

    def filter_models_by_family(self: Self, family_prefix: str) -> list[ModelInfo]:
        """Filter models by family prefix."""
        return [
            model
            for model in self.list_models()
            if model.name.startswith(family_prefix)
        ]

    def extract_model_sizes(
        self: Self, model_names: list[str]
    ) -> list[tuple[str, float]]:
        """Extract model sizes from model names."""
        size_pattern = re.compile(r"(\d+(?:\.\d+)?)[bB]")
        model_sizes = []

        for name in model_names:
            match = size_pattern.search(name.replace(":", "-"))
            size = float(match.group(1)) if match else 0
            if not match:
                logger.warning(f"Could not extract size for model: {name}")
            model_sizes.append((name, size))

        return model_sizes


def get_models_from_profile(profile_path: str) -> list[str]:
    """Load a YAML profile file and extract model names."""
    try:
        with open(profile_path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
            profile = ProfileConfig.model_validate(data)
    except (FileNotFoundError, yaml.YAMLError) as e:
        logger.warning(f"Error reading profile {profile_path}: {e}")
        return []
    except Exception as e:
        logger.warning(f"Invalid profile format in {profile_path}: {e}")
        return []

    return profile.models
