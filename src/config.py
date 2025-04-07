"""Configuration module for LLM Benchmark.

This module provides functionality to load, validate, and manage configuration settings.
"""

import os
import yaml
import logging
from typing import Dict, List, Optional, Any, Union
from pydantic import BaseModel, Field, field_validator, model_validator

logger = logging.getLogger(__name__)


class ProfileConfig(BaseModel):
    """Configuration model for a benchmark profile."""

    # Models to benchmark
    models: List[str] = Field(
        default_factory=lambda: ["llama2:7b", "llama2:13b", "llama2:70b"],
        description="List of models to benchmark",
    )

    # Prompts to use for benchmarking
    prompts: List[str] = Field(
        default_factory=lambda: [
            "Explain the concept of artificial intelligence in simple terms.",
            "What are the key differences between machine learning and deep learning?",
            "Describe the potential impact of large language models on society.",
        ],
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
    max_tokens: Optional[int] = Field(
        default=1000, ge=1, description="Maximum tokens to generate"
    )

    # Number of runs per model for statistical significance
    runs_per_model: int = Field(
        default=3,
        ge=1,
        description="Number of runs per model for statistical significance",
    )

    @field_validator("temperature")
    def validate_temperature(cls, v):
        """Validate that temperature is between 0.0 and 1.0."""
        if v < 0.0 or v > 1.0:
            raise ValueError(f"Temperature must be between 0.0 and 1.0, got {v}")
        return v

    @field_validator("max_tokens")
    def validate_max_tokens(cls, v):
        """Validate that max_tokens is positive or None."""
        if v is not None and v < 1:
            raise ValueError(f"Max tokens must be positive, got {v}")
        return v

    @field_validator("runs_per_model")
    def validate_runs_per_model(cls, v):
        """Validate that runs_per_model is positive."""
        if v < 1:
            raise ValueError(f"Runs per model must be positive, got {v}")
        return v


class OllamaConfig(BaseModel):
    """Configuration for Ollama interface."""

    # Mode can be "cli" or "api"
    mode: str = Field(
        default="cli", description="Interface mode, either 'cli' or 'api'"
    )

    # Path to Ollama executable (used in CLI mode)
    path: str = Field(
        default="ollama", description="Path to Ollama CLI executable (used in CLI mode)"
    )

    # URL to Ollama API service (used in API mode)
    url: str = Field(
        default="http://localhost:11434/api",
        description="URL to the Ollama API service (used in API mode)",
    )

    @field_validator("mode")
    def validate_mode(cls, v):
        """Validate that mode is either 'cli' or 'api'."""
        if v.lower() not in ["cli", "api"]:
            raise ValueError(f"Mode must be either 'cli' or 'api', got {v}")
        return v.lower()


class CommonConfig(BaseModel):
    """Common configuration shared across all profiles."""

    # Directory to save results
    output_dir: str = Field(default="results", description="Directory to save results")

    # Ollama configuration
    ollama: OllamaConfig = Field(
        default_factory=OllamaConfig, description="Ollama interface configuration"
    )


class BenchmarkConfig(BaseModel):
    """Main configuration model with common settings and profiles."""

    # Common settings
    common: CommonConfig = Field(
        default_factory=CommonConfig,
        description="Common settings shared across all profiles",
    )

    # Default profile to use
    default_profile: str = Field(
        default="default",
        description="Name of the default profile to use when none is specified",
    )

    # Profiles
    profiles: Dict[str, ProfileConfig] = Field(
        default_factory=lambda: {"default": ProfileConfig()},
        description="Benchmark profiles",
    )

    @model_validator(mode="after")
    def validate_default_profile(self):
        """Validate that the default profile exists."""
        if self.default_profile not in self.profiles:
            raise ValueError(
                f"Default profile '{self.default_profile}' not found in profiles"
            )

        return self

    def get_profile(self, profile_name: Optional[str] = None) -> ProfileConfig:
        """Get a profile configuration.

        Args:
            profile_name: Name of the profile to get. If None, returns the default profile.

        Returns:
            The profile configuration.

        Raises:
            ValueError: If the profile does not exist.
        """
        profile_name = profile_name or self.default_profile

        if profile_name not in self.profiles:
            raise ValueError(f"Profile '{profile_name}' not found in configuration")

        return self.profiles[profile_name]

    def list_profiles(self) -> Dict[str, str]:
        """List all available profiles with descriptions.

        Returns:
            Dictionary mapping profile names to descriptions.
        """
        return {
            name: f"{len(profile.models)} models, {len(profile.prompts)} prompts, {profile.runs_per_model} runs per model"
            for name, profile in self.profiles.items()
        }


def load_config(config_path: str) -> BenchmarkConfig:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the configuration file.

    Returns:
        BenchmarkConfig object with loaded configuration.
    """
    try:
        with open(config_path, "r") as f:
            config_data = yaml.safe_load(f)

        logger.debug(f"Loaded configuration from {config_path}")
        return BenchmarkConfig(**config_data)
    except Exception as e:
        logger.error(f"Failed to load configuration from {config_path}: {e}")
        raise RuntimeError(f"Failed to load configuration: {e}")


def save_config(config: BenchmarkConfig, output_path: str) -> None:
    """Save configuration to a YAML file.

    Args:
        config: BenchmarkConfig object to save.
        output_path: Path to save the configuration file.
    """
    try:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        # Convert to dictionary and save as YAML
        config_dict = config.dict()
        with open(output_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False)

        logger.debug(f"Saved configuration to {output_path}")
    except Exception as e:
        logger.error(f"Failed to save configuration to {output_path}: {e}")
        raise RuntimeError(f"Failed to save configuration: {e}")


def generate_default_config(output_path: str) -> BenchmarkConfig:
    """Generate a default configuration file with multiple profiles.

    Args:
        output_path: Path to save the default configuration.

    Returns:
        BenchmarkConfig object with default settings.
    """
    # Create default configuration with multiple profiles
    config = BenchmarkConfig(
        common=CommonConfig(
            output_dir="results",
            ollama=OllamaConfig(
                mode="cli", path="ollama", url="http://localhost:11434/api"
            ),
        ),
        default_profile="default",
        profiles={
            "default": ProfileConfig(
                models=["llama2:7b", "llama2:13b", "llama2:70b"],
                prompts=[
                    "Explain the concept of artificial intelligence in simple terms.",
                    "What are the key differences between machine learning and deep learning?",
                    "Describe the potential impact of large language models on society.",
                ],
                system_prompt="You are a helpful AI assistant. Provide clear and concise responses.",
                temperature=0.7,
                max_tokens=1000,
                runs_per_model=3,
                report_name="benchmark_report",
            ),
            "quick": ProfileConfig(
                models=["llama2:7b"],
                prompts=[
                    "Explain the concept of artificial intelligence in simple terms."
                ],
                system_prompt="You are a helpful AI assistant. Provide clear and concise responses.",
                temperature=0.7,
                max_tokens=500,
                runs_per_model=1,
                report_name="quick_benchmark_report",
            ),
            "performance": ProfileConfig(
                models=["llama2:7b", "llama2:13b", "llama2:70b"],
                prompts=[
                    "Explain the concept of artificial intelligence in simple terms.",
                    "What are the key differences between machine learning and deep learning?",
                ],
                system_prompt="You are a helpful AI assistant. Provide clear and concise responses.",
                temperature=0.7,
                max_tokens=1000,
                runs_per_model=5,
                report_name="performance_benchmark_report",
            ),
        },
    )

    save_config(config, output_path)
    return config
