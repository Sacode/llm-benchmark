"""Model Manager for LLM Benchmark.

This module provides functionality to manage different sized LLM models.
"""

import logging
from typing import Dict, List, Optional, Any, Tuple

from src.ollama.ollama_interface import OllamaInterface

logger = logging.getLogger(__name__)

class ModelManager:
    """Manager for LLM models."""

    def __init__(
        self,
        ollama_config: Dict[str, Any] = None,
        use_mock: bool = False
    ):
        """Initialize the ModelManager.

        Args:
            ollama_config: Configuration for Ollama interface. Should contain 'mode', 'path', and 'url'.
            use_mock: Whether to use the mock Ollama interface for testing.
        """
        # Set default Ollama configuration if not provided
        if ollama_config is None:
            ollama_config = {
                "mode": "cli",
                "path": "ollama",
                "url": "http://localhost:11434/api"
            }
        
        if use_mock:
            from src.ollama.mock_ollama_interface import MockOllamaInterface
            self.ollama_interface = MockOllamaInterface(ollama_config.get("path", "ollama"))
            logger.info("Using mock Ollama interface for testing")
        else:
            self.ollama_interface = OllamaInterface(
                mode=ollama_config.get("mode", "cli"),
                ollama_path=ollama_config.get("path", "ollama"),
                ollama_url=ollama_config.get("url", "http://localhost:11434/api")
            )
        self.loaded_models = set()
        logger.debug("ModelManager initialized")

    def list_models(self) -> List[Dict[str, Any]]:
        """List available models from Ollama.

        Returns:
            List of available models with their metadata.
        """
        return self.ollama_interface.list_models()

    def get_models_to_benchmark(self, family_prefixes: Optional[List[str]] = None) -> List[str]:
        """Get models to benchmark, optionally filtered by family prefixes.

        Args:
            family_prefixes: Optional list of family prefixes to filter models by.

        Returns:
            List of model names to benchmark.
        """
        all_models = self.list_models()
        
        if not family_prefixes:
            # Return all models if no family prefixes specified
            return [model.get('name') for model in all_models if model.get('name')]
        
        # Filter models by family prefixes
        benchmark_models = []
        for prefix in family_prefixes:
            for model in all_models:
                model_name = model.get('name', '')
                if model_name and model_name.startswith(prefix):
                    benchmark_models.append(model_name)
        
        return benchmark_models

    def load_model(self, model_name: str) -> Dict[str, Any]:
        """Load a model for benchmarking.

        Args:
            model_name: Name of the model to load.

        Returns:
            Dictionary containing model information.
        """
        logger.info(f"Loading model: {model_name}")
        
        # Check if model is already available
        model_info = self.get_model_info(model_name)
        
        # If not available, pull it
        if not model_info:
            self.ollama_interface.pull_model(model_name)
            model_info = self.get_model_info(model_name)
            if not model_info:
                raise RuntimeError(f"Failed to load model: {model_name}")
        
        # Mark model as loaded
        self.loaded_models.add(model_name)
        
        return model_info

    def unload_model(self, model_name: str) -> None:
        """Unload a model after benchmarking.

        Args:
            model_name: Name of the model to unload.
        """
        logger.info(f"Unloading model: {model_name}")
        
        if model_name in self.loaded_models:
            self.ollama_interface.unload_model(model_name)
            self.loaded_models.remove(model_name)
        else:
            logger.warning(f"Model {model_name} was not marked as loaded")

    def run_model(
        self,
        model_name: str,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run a model with a prompt and return the response.

        Args:
            model_name: Name of the model to run.
            prompt: The prompt to send to the model.
            system_prompt: Optional system prompt to set context.
            temperature: Sampling temperature (0.0 to 1.0).
            max_tokens: Maximum number of tokens to generate.

        Returns:
            Dictionary containing the model response and metadata.
        """
        # Ensure model is loaded before running
        if model_name not in self.loaded_models:
            self.load_model(model_name)
            
        return self.ollama_interface.run_model(
            model_name=model_name,
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def get_model_info(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Get information about a specific model.

        Args:
            model_name: Name of the model to get information for.

        Returns:
            Dictionary containing model information, or None if not found.
        """
        models = self.list_models()
        for model in models:
            if model.get('name') == model_name:
                return model
        return None

    def filter_models_by_family(self, family_prefix: str) -> List[Dict[str, Any]]:
        """Filter models by family prefix.

        Args:
            family_prefix: Prefix to filter models by (e.g., 'llama2', 'gemma').

        Returns:
            List of models in the specified family.
        """
        models = self.list_models()
        return [model for model in models if model.get('name', '').startswith(family_prefix)]
        
    def extract_model_sizes(self, model_names: List[str]) -> List[Tuple[str, float]]:
        """Extract model sizes from model names.

        Args:
            model_names: List of model names.

        Returns:
            List of tuples containing model name and size in billions of parameters.
        """
        model_sizes = []
        
        for name in model_names:
            # Try to extract size from common naming patterns
            # Examples: llama2:7b, llama2-13b, gpt-j-6b, etc.
            size = None
            
            # Look for patterns like "7b", "13b", etc.
            parts = name.lower().replace(":", "-").split("-")
            for part in parts:
                if part.endswith("b") and part[:-1].isdigit():
                    size = float(part[:-1])
                    break
            
            if size is None:
                logger.warning(f"Could not extract size for model: {name}")
                # Use a default size or skip
                size = 0
            
            model_sizes.append((name, size))
        
        return model_sizes