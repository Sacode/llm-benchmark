"""
Configuration module for LLM Benchmark.

This module provides functionality to load, validate, and manage configuration settings.
"""

from __future__ import annotations

import logging
import os
from typing import Self

import yaml
from pydantic import BaseModel, Field, model_validator

from llm_benchmark.benchmark_types import BenchmarkType, ModelDefinition

logger: logging.Logger = logging.getLogger(__name__)


class ModelFamily(BaseModel):
    """Model family for the benchmark."""

    name: str = Field(
        description="Name of the model family",
    )

    models: list[ModelDefinition] = Field(
        description="List of model definitions",
    )

class RunConfig(BaseModel):
    """Configuration model for a benchmark run."""

    name: str = Field(
        description="Name of the run configuration",
    )
    
    context_lengths: list[int] = Field(
        description="List of context lengths to benchmark",
    )

    batch_sizes: list[int] = Field(
        description="List of batch sizes to benchmark",
    )

    prompt_len: int = Field(
        description="Length of the prompt to use for benchmarking",
    )


class ProfileConfig(BaseModel):
    """Configuration model for a benchmark profile."""

    model_family: str = Field(
        description="Name of the model family to benchmark",
    )

    run_config: str = Field(
        description="Name of the run configuration to use",
    )

    benchmark_mode: BenchmarkType = Field(
        default=BenchmarkType.FULL,
        description="Type of benchmark to run (full, minimal, or sampled)",
    )

    vllm_engine_args: dict[str, object] = Field(
        description="Engine arguments for the model",
    )

    complexity_limit: int | None = Field(
        default=None,
        description="Maximum allowed complexity for this profile (optional)",
    )


class BenchmarkConfig(BaseModel):
    """Main configuration model with common settings and profiles."""

    output_dir: str = Field(
        default="results", description="Directory to save results")

    default_vllm_engine_args: dict[str, object] = Field(
        description="Default engine arguments for all profiles",
    )

    default_profile: str = Field(
        description="Name of the default profile to use when none is specified",
    )

    model_families: list[ModelFamily] = Field(
        description="Model families for the benchmark",
    )
    
    run_configs: list[RunConfig] = Field(
        description="Configurations for the benchmark run",
    )

    profiles: dict[str, ProfileConfig] = Field(
        description="Benchmark profiles",
    )

    @model_validator(mode="after")
    def validate_profiles(self: BenchmarkConfig) -> BenchmarkConfig:
        """Validate profiles and their references to model families."""
        # Validate that the default profile exists
        if self.default_profile not in self.profiles:
            raise ValueError(
                f"Default profile '{self.default_profile}' not found in profiles"
            )

        # Create lookups for faster validation
        family_lookup = {family.name: family for family in self.model_families}
        run_config_lookup = {cfg.name: cfg for cfg in self.run_configs}

        # Validate all profiles
        for profile_name, profile in self.profiles.items():
            # Validate model family exists
            if profile.model_family not in family_lookup:
                raise ValueError(
                    f"Profile '{profile_name}' references non-existent model family '{profile.model_family}'"
                )

            # Validate run config exists
            if profile.run_config not in run_config_lookup:
                raise ValueError(
                    f"Profile '{profile_name}' references non-existent run config '{profile.run_config}'"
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
                f"Model family: {profile.model_family}, "
                f"type: {profile.benchmark_mode.value}"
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

    def list_models(self: Self) -> dict[str, str]:
        """
        List all available models with descriptions.

        Returns
        -------
            Dictionary mapping model identifiers to descriptions.

        """
        models = {}
        for family in self.model_families:
            for model in family.models:
                model_id = f"{family.name}/{model.name}"
                description = (
                    f"{model.name} ({model.size_b}B parameters)"
                )
                models[model_id] = description
        return models

    def get_profile_models(
        self: Self, profile_name: str | None = None
    ) -> list[ModelDefinition]:
        """
        Get all models for a profile's family.

        Args:
        ----
            profile_name: Name of the profile to get models for.
                If None, uses the default profile.

        Returns:
        -------
            List of all model definitions in the profile's family.

        """
        profile = self.get_profile(profile_name)
        
        # Find the family
        family = next(
            (f for f in self.model_families if f.name == profile.model_family), None
        )
        if family is None:
            raise ValueError(
                f"Model family '{profile.model_family}' not found")

        return family.models

    def find_model(
        self: Self, family_name: str, model_name: str
    ) -> ModelDefinition:
        """
        Find a model by family name and model name.

        Args:
        ----
            family_name: Name of the model family.
            model_name: Name of the model.

        Returns:
        -------
            The model definition.

        Raises:
        ------
            ValueError: If the model family or model is not found.

        """
        # Find the family
        family = next(
            (f for f in self.model_families if f.name == family_name), None)
        if family is None:
            raise ValueError(f"Model family '{family_name}' not found")

        # Find the model
        model = next((m for m in family.models if m.name == model_name), None)
        if model is None:
            raise ValueError(
                f"Model '{model_name}' not found in family '{family_name}'"
            )

        return model

    def get_run_config(self: Self, name: str) -> RunConfig:
        """
        Get a run configuration by name.

        Args:
        ----
            name: Name of the run configuration to get.

        Returns:
        -------
            The run configuration.

        Raises:
        ------
            ValueError: If the run configuration is not found.

        """
        for config in self.run_configs:
            if config.name == name:
                return config
        raise ValueError(f"Run configuration '{name}' not found")
