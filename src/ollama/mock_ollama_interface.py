"""Mock Ollama Interface for LLM Benchmark Testing.

This module provides a mock implementation of the Ollama interface for testing purposes.
"""

import logging
import time
import json
from typing import Dict, List, Optional, Any

logger = logging.getLogger(__name__)

class MockOllamaInterface:
    """Mock interface for Ollama CLI."""

    def __init__(self, ollama_path: str = "ollama"):
        """Initialize the MockOllamaInterface.

        Args:
            ollama_path: Path to the Ollama CLI executable (not used in mock).
        """
        self.ollama_path = ollama_path
        logger.debug("MockOllamaInterface initialized")

    def _validate_ollama(self) -> None:
        """Mock validation that always succeeds."""
        logger.debug("Mock Ollama validation successful")

    def list_models(self) -> List[Dict[str, Any]]:
        """List mock available models.

        Returns:
            List of mock available models with their metadata.
        """
        mock_models = [
            {"name": "llama2:7b", "size": "3.8 GB", "modified": "2023-10-15"},
            {"name": "llama2:13b", "size": "7.3 GB", "modified": "2023-10-15"},
            {"name": "llama2:70b", "size": "39.1 GB", "modified": "2023-10-15"},
        ]
        return mock_models

    def pull_model(self, model_name: str) -> None:
        """Mock pulling a model.

        Args:
            model_name: Name of the model to pull.
        """
        logger.info(f"Mock: Successfully pulled model: {model_name}")

    def unload_model(self, model_name: str) -> None:
        """Mock unloading a model.

        Args:
            model_name: Name of the model to unload.
        """
        logger.info(f"Mock: Successfully unloaded model: {model_name}")

    def run_model(
        self,
        model_name: str,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Mock running a model with a prompt.

        Args:
            model_name: Name of the model to run.
            prompt: The prompt to send to the model.
            system_prompt: Optional system prompt to set context.
            temperature: Sampling temperature (0.0 to 1.0).
            max_tokens: Maximum number of tokens to generate.

        Returns:
            Dictionary containing the mock model response and metadata.
        """
        # Simulate different processing times based on model size
        if "7b" in model_name:
            processing_time = 0.5
        elif "13b" in model_name:
            processing_time = 1.0
        elif "70b" in model_name:
            processing_time = 2.0
        else:
            processing_time = 1.0
            
        # Simulate processing
        time.sleep(processing_time)
        
        # Generate a mock response
        response = f"This is a mock response from {model_name} for prompt: {prompt[:30]}..."
        
        # Create a mock response object similar to what Ollama would return
        return {
            "model": model_name,
            "created_at": "2023-11-06T10:00:00.000000Z",
            "response": response,
            "done": True,
            "context": [1, 2, 3],  # Mock context
            "total_duration": processing_time * 1000000000,  # in nanoseconds
            "load_duration": int(processing_time * 0.1 * 1000000000),
            "prompt_eval_duration": int(processing_time * 0.3 * 1000000000),
            "eval_duration": int(processing_time * 0.6 * 1000000000),
            "prompt_eval_count": len(prompt) // 4,  # Rough approximation
            "eval_count": len(response) // 4,  # Rough approximation
        }