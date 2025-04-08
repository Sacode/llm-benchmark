"""
Tests for the Ollama adapter factory in LLM Benchmark.

This module tests the factory pattern implementation for creating Ollama adapters.
"""

import unittest
from enum import Enum
from unittest.mock import patch

from llm_benchmark.ollama.api_adapter import OllamaAPIAdapter
from llm_benchmark.ollama.cli_adapter import OllamaCLIAdapter
from llm_benchmark.ollama.exceptions import OllamaError
from llm_benchmark.ollama.factory import create_ollama_adapter
from llm_benchmark.ollama.mock_adapter import MockOllamaAdapter
from llm_benchmark.ollama.types import AdapterMode, OllamaAdapterConfig


class TestOllamaFactory(unittest.TestCase):
    """Test cases for the Ollama adapter factory."""

    def test_create_mock_adapter(self) -> None:
        """Test creating a mock adapter."""
        config = OllamaAdapterConfig(
            mode=AdapterMode.MOCK,
            ollama_path="ollama",
            ollama_url="http://localhost:11434/api",
        )
        adapter = create_ollama_adapter(config)
        self.assertIsInstance(adapter, MockOllamaAdapter)

    def test_create_cli_adapter(self) -> None:
        """Test creating a CLI adapter."""
        with patch(
            "llm_benchmark.ollama.cli_adapter.OllamaCLIAdapter._validate_ollama"
        ):
            config = OllamaAdapterConfig(
                mode=AdapterMode.CLI,
                ollama_path="/custom/path/to/ollama",
                ollama_url="http://localhost:11434/api",
                retry_attempts=2,
                retry_delay=0.5,
                timeout=30,
            )
            adapter = create_ollama_adapter(config)
            self.assertIsInstance(adapter, OllamaCLIAdapter)
            self.assertEqual(adapter.ollama_path, "/custom/path/to/ollama")
            self.assertEqual(adapter.retry_attempts, 2)
            self.assertEqual(adapter.retry_delay, 0.5)
            self.assertEqual(adapter.timeout, 30)

    def test_create_api_adapter(self) -> None:
        """Test creating an API adapter."""
        with patch(
            "llm_benchmark.ollama.api_adapter.OllamaAPIAdapter._validate_ollama"
        ):
            config = OllamaAdapterConfig(
                mode=AdapterMode.API,
                ollama_path="ollama",
                ollama_url="http://custom-server:11434/api",
                timeout=60,
            )
            adapter = create_ollama_adapter(config)
            self.assertIsInstance(adapter, OllamaAPIAdapter)
            self.assertEqual(adapter.ollama_url, "http://custom-server:11434/api")
            self.assertEqual(adapter.timeout, 60)

    # Removed test_create_adapter_with_config as config parameter has been removed

    def test_invalid_mode(self) -> None:
        """Test that an invalid mode raises a ValueError."""

        # Create a custom enum value that doesn't exist in AdapterMode
        # This is a hack for testing purposes only
        class CustomEnum(str, Enum):
            INVALID = "invalid_mode"

        config = OllamaAdapterConfig(
            mode=CustomEnum.INVALID,
            ollama_path="ollama",
            ollama_url="http://localhost:11434/api",
        )
        with self.assertRaises(ValueError):
            create_ollama_adapter(config)

    def test_adapter_initialization_error(self) -> None:
        """Test that an error during adapter initialization is properly handled."""
        config = OllamaAdapterConfig(
            ollama_path="ollama", ollama_url="http://localhost:11434/api"
        )
        with (
            patch(
                "llm_benchmark.ollama.api_adapter.OllamaAPIAdapter._validate_ollama",
                side_effect=OllamaError("Connection failed"),
            ),
            self.assertRaises(OllamaError),
        ):
            config = OllamaAdapterConfig(
                mode=AdapterMode.API,
                ollama_path="ollama",
                ollama_url="http://localhost:11434/api",
            )
            create_ollama_adapter(config)

    # Note: The register_adapter tests have been removed
    # as the register_adapter function is no longer part of the factory module.
    # If this functionality is needed, it should be implemented separately.


if __name__ == "__main__":
    unittest.main()
