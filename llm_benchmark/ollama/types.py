"""Type definitions for Ollama integration in LLM Benchmark."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class ModelInfo(BaseModel):
    """Model information returned by Ollama."""

    name: str
    size: str
    modified: str
    modified_at: str | None = None
    model: str | None = None
    digest: str | None = None
    details: dict[str, object] | None = None
    tags: list[str] | None = None
    parameter_size: int | None = None
    quantization_level: str | None = None


class ModelResponse(BaseModel):
    """Response from running an Ollama model."""

    model: str
    created_at: str
    response: str
    done: bool
    context: list[int] | None = None
    total_duration: float
    load_duration: float
    prompt_eval_duration: float
    eval_duration: float
    prompt_eval_count: int
    eval_count: int
    message: Message | None = None
    other_metadata: dict[str, object] | None = None


class ModelRunParameters(BaseModel):
    """Parameters for running an Ollama model."""

    model_name: str = Field(..., description="Name of the model to run", min_length=1)
    prompt: str = Field(
        ..., description="The prompt to send to the model", min_length=1
    )
    system_prompt: str | None = Field(None, description="Optional system prompt")
    temperature: float = Field(
        0.7, description="Temperature for sampling (0.0 to 1.0)", ge=0.0, le=1.0
    )
    max_tokens: int | None = Field(
        None, description="Maximum number of tokens to generate", gt=0
    )


# Adapter mode type definition
class AdapterMode(str, Enum):
    """Enum representing the available Ollama adapter modes."""

    MOCK = "mock"
    CLI = "cli"
    API = "api"


class OllamaAdapterConfig(BaseModel):
    """Unified configuration for all Ollama adapters."""

    # Adapter mode
    mode: AdapterMode = Field(
        AdapterMode.API, description="Mode of operation for the Ollama adapter"
    )

    # Common configuration options
    timeout: int | None = Field(None, description="Request timeout in seconds", gt=0)

    # API adapter specific options
    ollama_url: str | None = Field(
        "http://localhost:11434/api",
        description="URL of the Ollama API (for API mode)",
    )

    # CLI adapter specific options
    ollama_path: str | None = Field(
        "ollama", description="Path to the Ollama executable (for CLI mode)"
    )
    retry_attempts: int | None = Field(
        0, description="Number of retry attempts for CLI commands (for CLI mode)", ge=0
    )
    retry_delay: float | None = Field(
        1.0,
        description="Delay between retry attempts in seconds (for CLI mode)",
        ge=0.0,
    )
    model_params: dict[str, object] = Field(
        default_factory=dict, description="Extra model parameters for API adapter"
    )
    cli_params: dict[str, object] = Field(
        default_factory=dict, description="Extra CLI parameters for CLI adapter"
    )
    env_vars: dict[str, str] = Field(
        default_factory=dict, description="Environment variables for CLI adapter"
    )
    headers: dict[str, str] = Field(
        default_factory=dict, description="HTTP headers for API adapter"
    )
    verify_ssl: bool = True
    capture_stderr: bool = True
    available_models: list[str] = Field(
        default_factory=list, description="Mock adapter available models"
    )
    downloaded_models: list[str] = Field(
        default_factory=list, description="Mock adapter downloaded models"
    )
    response_delay: float = 0.5


class Message(BaseModel):
    """A message exchanged with the model."""

    role: str
    content: str
    images: list[str] | None = None


class PullProgress(BaseModel):
    """Progress information when pulling a model."""

    status: str | None = None
    digest: str | None = None
    total: int | None = None
    completed: int | None = None
    error: str | None = None


__all__: list[str] = [
    "AdapterMode",
    "Message",
    "ModelInfo",
    "ModelResponse",
    "ModelRunParameters",
    "OllamaAdapterConfig",
    "PullProgress",
]
