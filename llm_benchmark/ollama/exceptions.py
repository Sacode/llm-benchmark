"""Custom exceptions for Ollama integration in LLM Benchmark."""


class OllamaError(Exception):
    """Base exception for all Ollama-related errors."""

    model_name: str | None
    endpoint: str | None
    reason: str | None

    def __init__(
        self,
        message: str,
        model_name: str | None = None,
        endpoint: str | None = None,
        reason: str | None = None,
    ) -> None:
        """Initialize the OllamaError with context information."""
        self.model_name = model_name
        self.endpoint = endpoint
        self.reason = reason

        # Build a detailed error message
        detailed_message = message
        if endpoint is not None:
            detailed_message += f" (endpoint: {endpoint})"
        if model_name is not None:
            detailed_message += f" (model: {model_name})"
        if reason is not None:
            detailed_message += f": {reason}"

        super().__init__(detailed_message)


__all__ = ["OllamaError"]
