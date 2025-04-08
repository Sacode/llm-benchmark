"""
Mock test script for OllamaInterface.

This script tests the OllamaInterface using mocks to simulate Ollama responses.
"""

import json
import logging
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

from llm_benchmark.ollama.types import AdapterMode

# Add the project root to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from llm_benchmark.ollama import create_ollama_adapter
from llm_benchmark.ollama.types import OllamaAdapterConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


class TestOllamaInterface(unittest.TestCase):
    """Test cases for OllamaInterface using mocks."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        # Sample model data for mocking responses
        self.sample_models = [
            {
                "name": "llama2:7b",
                "model": "llama2",
                "modified_at": "2023-08-02T18:17:55Z",
                "size": 3791730638,
                "digest": (
                    "sha256:4a10a5af5c7b23c0c66ce5027774bac9f1a8c06ab4e2b7c7"
                    "b0e387e02765a516"
                ),
            },
            {
                "name": "qwen2.5:0.5b-instruct-q4_K_M",
                "model": "qwen2.5",
                "modified_at": "2023-09-15T12:30:45Z",
                "size": 567890123,
                "digest": (
                    "sha256:1a2b3c4d5e6f7g8h9i0j1k2l3m4n5o6p7q8r9s0t1u2v3w4x"
                    "5y6z7a8b9c0d1e"
                ),
            },
        ]

        # Sample response for run_model
        self.sample_run_response = {
            "model": "qwen2.5:0.5b-instruct-q4_K_M",
            "created_at": "2023-09-15T12:35:45Z",
            "response": (
                "A large language model is a sophisticated AI system trained on "
                "vast amounts of text data to understand and generate "
                "human-like language."
            ),
            "done": True,
            "context": [1, 2, 3, 4, 5],
            "total_duration": 1234567890,
            "load_duration": 123456789,
            "prompt_eval_count": 10,
            "prompt_eval_duration": 12345678,
            "eval_count": 100,
            "eval_duration": 123456789,
        }

    @patch("llm_benchmark.ollama.ollama_interface.OllamaInterface._validate_ollama")
    @patch("subprocess.run")
    def test_list_models_cli(
        self, mock_run: MagicMock, mock_validate: MagicMock
    ) -> None:
        """Test list_models in CLI mode."""
        # Mock _validate_ollama to do nothing
        mock_validate.return_value = None

        # Mock subprocess.run for CLI mode
        mock_process = MagicMock()
        mock_process.stdout = "\n".join([
            json.dumps(model) for model in self.sample_models
        ])
        mock_process.returncode = 0
        mock_run.return_value = mock_process

        # Create OllamaInterface in CLI mode
        config = OllamaAdapterConfig(
            ollama_path="ollama", ollama_url="http://localhost:11434/api"
        )
        config.mode = AdapterMode.CLI
        ollama = create_ollama_adapter(config)

        # Call list_models
        models = ollama.list_models()

        # Verify the result
        self.assertEqual(len(models), 2)
        self.assertEqual(models[0].name, "llama2:7b")
        self.assertEqual(models[1].name, "qwen2.5:0.5b-instruct-q4_K_M")

        # Verify subprocess.run was called correctly
        mock_run.assert_called_once_with(
            ["ollama", "list", "--json"], capture_output=True, text=True, check=True
        )

        logger.info("list_models CLI test passed")

    @patch("llm_benchmark.ollama.ollama_interface.OllamaInterface._validate_ollama")
    @patch("requests.get")
    def test_list_models_api(
        self, mock_get: MagicMock, mock_validate: MagicMock
    ) -> None:
        """Test list_models in API mode."""
        # Mock _validate_ollama to do nothing
        mock_validate.return_value = None

        # Mock requests.get for API mode
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"models": self.sample_models}
        mock_get.return_value = mock_response

        # Create OllamaInterface in API mode
        config = OllamaAdapterConfig(
            ollama_path="ollama", ollama_url="http://localhost:11434/api"
        )
        config.mode = AdapterMode.API
        ollama = create_ollama_adapter(config)

        # Call list_models
        models = ollama.list_models()

        # Verify the result
        self.assertEqual(len(models), 2)
        self.assertEqual(models[0].name, "llama2:7b")
        self.assertEqual(models[1].name, "qwen2.5:0.5b-instruct-q4_K_M")

        # Verify requests.get was called correctly
        mock_get.assert_called_once_with("http://localhost:11434/api/tags", timeout=10)

        logger.info("list_models API test passed")

    @patch("llm_benchmark.ollama.ollama_interface.OllamaInterface._validate_ollama")
    @patch("subprocess.Popen")
    def test_run_model_cli(
        self, mock_popen: MagicMock, mock_validate: MagicMock
    ) -> None:
        """Test run_model in CLI mode."""
        # Mock _validate_ollama to do nothing
        mock_validate.return_value = None

        # Mock subprocess.Popen for CLI mode
        mock_process = MagicMock()
        mock_process.returncode = 0
        mock_process.communicate.return_value = (
            json.dumps(self.sample_run_response),
            "",
        )
        mock_popen.return_value = mock_process

        # Create OllamaInterface in CLI mode
        config = OllamaAdapterConfig(
            ollama_path="ollama", ollama_url="http://localhost:11434/api"
        )
        config.mode = AdapterMode.CLI
        ollama = create_ollama_adapter(config)

        # Call run_model
        response = ollama.run_model(
            model_name="qwen2.5:0.5b-instruct-q4_K_M",
            prompt="Explain what is a large language model in one sentence.",
            temperature=0.7,
            max_tokens=100,
        )

        # Verify the result
        self.assertEqual(response.model, "qwen2.5:0.5b-instruct-q4_K_M")
        self.assertTrue(
            (response.message.content if response.message else response.response) != ""
        )
        self.assertTrue(response.done)

        # Verify subprocess.Popen was called correctly
        mock_popen.assert_called_once()
        args, kwargs = mock_popen.call_args
        self.assertEqual(args[0][0], "ollama")
        self.assertEqual(args[0][1], "run")
        self.assertEqual(args[0][2], "qwen2.5:0.5b-instruct-q4_K_M")
        self.assertEqual(args[0][3], "--json")

        logger.info("run_model CLI test passed")

    @patch("llm_benchmark.ollama.ollama_interface.OllamaInterface._validate_ollama")
    @patch("requests.post")
    def test_run_model_api(
        self, mock_post: MagicMock, mock_validate: MagicMock
    ) -> None:
        """Test run_model in API mode."""
        # Mock _validate_ollama to do nothing
        mock_validate.return_value = None

        # Mock requests.post for API mode
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = self.sample_run_response
        mock_post.return_value = mock_response

        # Create OllamaInterface in API mode
        config = OllamaAdapterConfig(
            ollama_path="ollama", ollama_url="http://localhost:11434/api"
        )
        config.mode = AdapterMode.API
        ollama = create_ollama_adapter(config)

        # Call run_model
        response = ollama.run_model(
            model_name="qwen2.5:0.5b-instruct-q4_K_M",
            prompt="Explain what is a large language model in one sentence.",
            temperature=0.7,
            max_tokens=100,
        )

        # Verify the result
        self.assertEqual(response.model, "qwen2.5:0.5b-instruct-q4_K_M")
        self.assertTrue(
            (response.message.content if response.message else response.response) != ""
        )
        self.assertTrue(response.done)

        # Verify requests.post was called correctly
        mock_post.assert_called_once()
        args, kwargs = mock_post.call_args
        self.assertEqual(args[0], "http://localhost:11434/api/generate")
        self.assertEqual(kwargs["json"]["model"], "qwen2.5:0.5b-instruct-q4_K_M")
        self.assertEqual(
            kwargs["json"]["prompt"],
            "Explain what is a large language model in one sentence.",
        )
        self.assertEqual(kwargs["json"]["temperature"], 0.7)
        self.assertEqual(kwargs["json"]["stream"], False)

        logger.info("run_model API test passed")

    @patch("llm_benchmark.ollama.ollama_interface.OllamaInterface._validate_ollama")
    @patch("subprocess.run")
    def test_pull_model_cli(
        self, mock_run: MagicMock, mock_validate: MagicMock
    ) -> None:
        """Test pull_model in CLI mode."""
        # Mock _validate_ollama to do nothing
        mock_validate.return_value = None

        # Mock subprocess.run for CLI mode
        mock_run.return_value = MagicMock(returncode=0)

        # Create OllamaInterface in CLI mode
        config = OllamaAdapterConfig(
            ollama_path="ollama", ollama_url="http://localhost:11434/api"
        )
        config.mode = AdapterMode.CLI
        ollama = create_ollama_adapter(config)

        # Call pull_model
        ollama.pull_model("qwen2.5:0.5b-instruct-q4_K_M")

        # Verify subprocess.run was called correctly
        mock_run.assert_called_once_with(
            ["ollama", "pull", "qwen2.5:0.5b-instruct-q4_K_M"], check=True
        )

        logger.info("pull_model CLI test passed")

    @patch("llm_benchmark.ollama.ollama_interface.OllamaInterface._validate_ollama")
    @patch("requests.post")
    def test_pull_model_api(
        self, mock_post: MagicMock, mock_validate: MagicMock
    ) -> None:
        """Test pull_model in API mode."""
        # Mock _validate_ollama to do nothing
        mock_validate.return_value = None

        # Mock requests.post for API mode
        mock_response = MagicMock()
        mock_response.status_code = 200
        # Mock the streaming response
        mock_response.iter_lines.return_value = [
            json.dumps({"status": "downloading model"}).encode(),
            json.dumps({"status": "verifying model"}).encode(),
            json.dumps({"status": "model downloaded"}).encode(),
        ]
        mock_post.return_value = mock_response

        # Create OllamaInterface in API mode
        config = OllamaAdapterConfig(
            ollama_path="ollama", ollama_url="http://localhost:11434/api"
        )
        config.mode = AdapterMode.API
        ollama = create_ollama_adapter(config)

        # Call pull_model
        ollama.pull_model("qwen2.5:0.5b-instruct-q4_K_M")

        # Verify requests.post was called correctly
        mock_post.assert_called_once_with(
            "http://localhost:11434/api/pull",
            json={"name": "qwen2.5:0.5b-instruct-q4_K_M"},
            stream=True,
            timeout=10,
        )

        logger.info("pull_model API test passed")

    @patch("llm_benchmark.ollama.ollama_interface.OllamaInterface._validate_ollama")
    @patch("subprocess.run")
    def test_unload_model_cli(
        self, mock_run: MagicMock, mock_validate: MagicMock
    ) -> None:
        """Test unload_model in CLI mode."""
        # Mock _validate_ollama to do nothing
        mock_validate.return_value = None

        # Mock subprocess.run for CLI mode
        mock_run.return_value = MagicMock(returncode=0)

        # Create OllamaInterface in CLI mode
        config = OllamaAdapterConfig(
            ollama_path="ollama", ollama_url="http://localhost:11434/api"
        )
        config.mode = AdapterMode.CLI
        ollama = create_ollama_adapter(config)

        # Call unload_model
        ollama.unload_model("qwen2.5:0.5b-instruct-q4_K_M")

        # Verify subprocess.run was called correctly
        mock_run.assert_called_once_with(
            ["ollama", "rm", "qwen2.5:0.5b-instruct-q4_K_M"], check=True
        )

        logger.info("unload_model CLI test passed")

    @patch("llm_benchmark.ollama.ollama_interface.OllamaInterface._validate_ollama")
    @patch("requests.delete")
    def test_unload_model_api(
        self, mock_delete: MagicMock, mock_validate: MagicMock
    ) -> None:
        """Test unload_model in API mode."""
        # Mock _validate_ollama to do nothing
        mock_validate.return_value = None

        # Mock requests.delete for API mode
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_delete.return_value = mock_response

        # Create OllamaInterface in API mode
        config = OllamaAdapterConfig(
            ollama_path="ollama", ollama_url="http://localhost:11434/api"
        )
        config.mode = AdapterMode.API
        ollama = create_ollama_adapter(config)

        # Call unload_model
        ollama.unload_model("qwen2.5:0.5b-instruct-q4_K_M")

        # Verify requests.delete was called correctly
        mock_delete.assert_called_once_with(
            "http://localhost:11434/api/delete",
            json={"name": "qwen2.5:0.5b-instruct-q4_K_M"},
            timeout=10,
        )

        logger.info("unload_model API test passed")


if __name__ == "__main__":
    unittest.main()
