"""
Configuration module for LLM Benchmark.

This module provides functionality to load, validate, and manage configuration settings.
"""

from __future__ import annotations

import logging
import os
from enum import Enum

from vllm import AsyncEngineArgs, SamplingParams
import yaml
from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self

logger: logging.Logger = logging.getLogger(__name__)


DEFAULT_ENGINE_ARGS = AsyncEngineArgs(
    gpu_memory_utilization=0.8,
    enforce_eager=True,
)


class ModelDefinition(BaseModel):
    """Model definition for the benchmark."""
    name: str = Field(
        description="Name of the model",
    )

    size_b: int = Field(
        description="Number of parameters in billions",
    )


class ModelFamilyVariant(BaseModel):
    """Variant of a model family."""
    name: str = Field(
        description="Name of the model family variant",
    )

    parameters_bits: int = Field(
        description="Number of bits per parameter",
    )

    models: list[ModelDefinition] = Field(
        description="List of model definitions for the variant",
    )


class ModelFamily(BaseModel):
    """Model family for the benchmark."""
    name: str = Field(
        description="Name of the model family",
    )

    variants: list[ModelFamilyVariant] = Field(
        description="List of variants for the model family",
    )


class ProfileConfig(BaseModel):
    """Configuration model for a benchmark profile."""

    model_family: str = Field(
        description="Name of the model family to benchmark",
    )

    model_variant: str = Field(
        description="Name of the model variant to benchmark",
    )

    model_sizes_b: list[int] = Field(
        description="List of model sizes to benchmark",
    )

    context_lengths: list[int] = Field(
        description="List of context lengths to benchmark",
    )

    batch_sizes: list[int] = Field(
        description="List of batch sizes to benchmark",
    )

    class BenchmarkType(str, Enum):
        """Type of benchmark to run."""
        FULL = "full"
        MINIMAL = "minimal"
        SAMPLED = "sampled"

    benchmark_type: BenchmarkType = Field(
        description="Type of benchmark to run (full, minimal, or sampled)",
    )

    prompt_len: int = Field(
        description="Length of the prompt to use for benchmarking",
    )

    vllm_sampling: SamplingParams = Field(
        description="Sampling parameters for the model",
    )

    vllm_engine_args: AsyncEngineArgs = Field(
        description="Engine arguments for the model",
    )


class BenchmarkConfig(BaseModel):
    """Main configuration model with common settings and profiles."""

    output_dir: str = Field(
        default="results", description="Directory to save results")

    default_engine_args: AsyncEngineArgs = Field(
        default=DEFAULT_ENGINE_ARGS,
        description="Default engine arguments for all profiles",
    )

    default_sampling: SamplingParams = Field(
        default=SamplingParams(),
        description="Default sampling parameters for all profiles",
    )

    default_profile: str = Field(
        description="Name of the default profile to use when none is specified",
    )

    model_definitions: list[ModelDefinition] = Field(
        description="Model definitions for the benchmark",
    )

    profiles: dict[str, ProfileConfig] = Field(
        description="Benchmark profiles",
    )

    @model_validator(mode="after")
    def validate_default_profile(self: BenchmarkConfig) -> BenchmarkConfig:
        """Validate that the default profile exists."""
        if self.default_profile not in self.profiles:
            raise ValueError(
                f"Default profile '{self.default_profile}' not found in profiles"
            )
        """Validate that all profiles have model sizes defined."""
        for profile_name, profile in self.profiles.items():
            if not profile.model_sizes_b:
                raise ValueError(
                    f"Profile '{profile_name}' has no model sizes defined"
                )
            # Validate that the model family and variant exist in model definitions
            # This would require additional validation logic based on the actual structure
            # of model_definitions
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
        """
        profile_name = profile_name or self.default_profile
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
                f"{len(profile.model_sizes_b)} model sizes, "
                f"{len(profile.context_lengths)} context lengths, "
                f"{len(profile.batch_sizes)} batch sizes, "
                f"type: {profile.benchmark_type.value}"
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
