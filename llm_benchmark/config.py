"""
Configuration module for LLM Benchmark.

This module provides functionality to load, validate, and manage configuration settings.
"""

from __future__ import annotations

import logging
import os

import yaml
from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self

from llm_benchmark.ollama.types import AdapterMode, OllamaAdapterConfig

logger: logging.Logger = logging.getLogger(__name__)


DEFAULT_MODELS: list[str] = ["llama2:7b", "llama2:13b", "llama2:70b"]

DEFAULT_PROMPTS: list[str] = [
    "Explain the concept of artificial intelligence in simple terms.",
    "What are the key differences between machine learning and deep learning?",
    "Describe the potential impact of large language models on society.",
]


class ProfileConfig(BaseModel):
    """Configuration model for a benchmark profile."""

    description: str | None = Field(
        default=None,
        description="Optional human-readable description of this profile",
    )

    # Models to benchmark
    models: list[str] = Field(
        default_factory=lambda: list(DEFAULT_MODELS),
        description="List of models to benchmark",
    )

    # Prompts to use for benchmarking
    prompts: list[str] = Field(
        default_factory=lambda: list(DEFAULT_PROMPTS),
        description="List of prompts to use for benchmarking",
    )

    # System prompt to set context
    system_prompt: str = Field(
        default="You are a helpful AI assistant. Provide clear and concise responses.",
        description="System prompt to set context",
    )

    # Sampling temperature (0.0 to 1.0)
    temperature: float = Field(
        default=0.7, ge=0.0, le=1.0, description="Sampling temperature (0.0 to 1.0)"
    )

    # Maximum tokens to generate
    max_tokens: int = Field(
        default=1000, ge=1, description="Maximum tokens to generate"
    )

    # Number of runs per model for statistical significance
    runs_per_model: int = Field(
        default=3,
        ge=1,
        description="Number of runs per model for statistical significance",
    )


class CommonConfig(BaseModel):
    """Common configuration shared across all profiles."""

    # Directory to save results
    output_dir: str = Field(default="results", description="Directory to save results")

    # Ollama configuration
    ollama: OllamaAdapterConfig = Field(
        default_factory=lambda: OllamaAdapterConfig(
            mode=AdapterMode.CLI,
            ollama_path="ollama",
            ollama_url="http://localhost:11434/api",
        ),
        description="Ollama interface configuration",
    )


# (moved import up)


class BenchmarkConfig(BaseModel):
    """Main configuration model with common settings and profiles."""

    common: CommonConfig = Field(
        default_factory=CommonConfig,
        description="Common settings shared across all profiles",
    )

    default_profile: str = Field(
        default="default",
        description="Name of the default profile to use when none is specified",
    )

    profiles: dict[str, ProfileConfig] = Field(
        default_factory=lambda: {"default": ProfileConfig()},
        description="Benchmark profiles",
    )

    @model_validator(mode="after")
    def validate_default_profile(self: BenchmarkConfig) -> BenchmarkConfig:
        """Validate that the default profile exists."""
        if self.default_profile not in self.profiles:
            raise ValueError(
                f"Default profile '{self.default_profile}' not found in profiles"
            )
        return self

    def get_profile(self: Self, profile_name: str | None = None) -> ProfileConfig:
        """
        Get a profile configuration.

        Args:
        ----
            profile_name: Name of the profile to get.
            If None, returns the default profile.

        Returns:
        -------
            The profile configuration.

        Raises:
        ------
            ValueError: If the profile does not exist.

        """
        profile_name = profile_name or self.default_profile
        if profile_name not in self.profiles:
            raise ValueError(f"Profile '{profile_name}' not found in configuration")
        return self.profiles[profile_name]

    def list_profiles(self: Self) -> dict[str, str]:
        """
        List all available profiles with descriptions.

        Returns
        -------
            Dictionary mapping profile names to descriptions.

        """
        return {
            name: (
                f"{len(profile.models)} models, "
                f"{len(profile.prompts)} prompts, "
                f"{profile.runs_per_model} runs per model"
            )
            for name, profile in self.profiles.items()
        }

    def export_schema(self: Self) -> dict[str, object]:
        """
        Export the JSON schema of the BenchmarkConfig.

        Returns
        -------
            The JSON schema as a dictionary.

        """
        return self.model_json_schema()

    def save_to_yaml(self: Self, path: str) -> None:
        """
        Save the current configuration to a YAML file.

        This method serializes the configuration to YAML format and writes it to the
        specified file path. The target directory will be created if it does not exist.

        Args:
        ----
            path: The file path where the YAML configuration will be saved.

        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(
                self.model_dump(),
                f,
                default_flow_style=False,
                sort_keys=False,
                indent=2,
            )

    @classmethod
    def load_from_yaml(cls: type[Self], path: str) -> BenchmarkConfig:
        """
        Load configuration from a YAML file, applying environment variable overrides.

        This method reads a YAML configuration file from the specified path
        and constructs
        a BenchmarkConfig instance from its contents.

        Args:
        ----
            path: The file path to the YAML configuration file.

        Returns:
        -------
            A BenchmarkConfig instance populated with the loaded configuration.

        """
        with open(path) as f:
            data: dict[str, object] = yaml.safe_load(f)
        return cls(**data)

    # No additional Pydantic config needed
