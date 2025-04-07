"""Ollama Interface for LLM Benchmark.

This module provides functionality to interface with Ollama CLI or API.
"""

import subprocess
import json
import logging
import requests
from typing import Dict, List, Optional, Any, Literal
from enum import Enum, auto

logger = logging.getLogger(__name__)

class OllamaMode(str, Enum):
    """Enum for Ollama interface modes."""
    CLI = "cli"
    API = "api"

class OllamaInterface:
    """Interface for Ollama CLI or API."""

    def __init__(
        self, 
        mode: str = "cli", 
        ollama_path: str = "ollama", 
        ollama_url: str = "http://localhost:11434/api"
    ):
        """Initialize the OllamaInterface.

        Args:
            mode: Interface mode, either "cli" or "api".
            ollama_path: Path to the Ollama CLI executable (used in CLI mode).
            ollama_url: URL to the Ollama API service (used in API mode).
        """
        self.mode = OllamaMode(mode.lower())
        self.ollama_path = ollama_path
        self.ollama_url = ollama_url
        self._validate_ollama()

    def _validate_ollama(self) -> None:
        """Validate that Ollama is installed and accessible."""
        if self.mode == OllamaMode.CLI:
            try:
                result = subprocess.run(
                    [self.ollama_path, "list"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                logger.debug(f"Ollama CLI validation successful: {result.stdout}")
            except (subprocess.SubprocessError, FileNotFoundError) as e:
                logger.error(f"Ollama CLI validation failed: {e}")
                raise RuntimeError(
                    f"Ollama not found or not accessible at {self.ollama_path}. "
                    "Please ensure Ollama is installed and accessible."
                )
        else:  # API mode
            try:
                response = requests.get(f"{self.ollama_url}/tags")
                response.raise_for_status()
                logger.debug(f"Ollama API validation successful: {response.status_code}")
            except requests.RequestException as e:
                logger.error(f"Ollama API validation failed: {e}")
                raise RuntimeError(
                    f"Ollama API not accessible at {self.ollama_url}. "
                    "Please ensure Ollama service is running and accessible."
                )

    def list_models(self) -> List[Dict[str, Any]]:
        """List available models from Ollama.

        Returns:
            List of available models with their metadata.
        """
        if self.mode == OllamaMode.CLI:
            try:
                result = subprocess.run(
                    [self.ollama_path, "list", "--json"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                models = [json.loads(line) for line in result.stdout.strip().split("\n") if line]
                return models
            except (subprocess.SubprocessError, json.JSONDecodeError) as e:
                logger.error(f"Failed to list models via CLI: {e}")
                raise RuntimeError(f"Failed to list models via CLI: {e}")
        else:  # API mode
            try:
                response = requests.get(f"{self.ollama_url}/tags")
                response.raise_for_status()
                data = response.json()
                # API returns models in a different format than CLI, so we need to transform it
                models = [
                    {
                        "name": model.get("name"),
                        "model": model.get("model"),
                        "modified_at": model.get("modified_at"),
                        "size": model.get("size"),
                        "digest": model.get("digest"),
                    }
                    for model in data.get("models", [])
                ]
                return models
            except (requests.RequestException, json.JSONDecodeError) as e:
                logger.error(f"Failed to list models via API: {e}")
                raise RuntimeError(f"Failed to list models via API: {e}")

    def pull_model(self, model_name: str) -> None:
        """Pull a model from Ollama.

        Args:
            model_name: Name of the model to pull.
        """
        if self.mode == OllamaMode.CLI:
            try:
                subprocess.run(
                    [self.ollama_path, "pull", model_name],
                    check=True,
                )
                logger.info(f"Successfully pulled model: {model_name}")
            except subprocess.SubprocessError as e:
                logger.error(f"Failed to pull model {model_name} via CLI: {e}")
                raise RuntimeError(f"Failed to pull model {model_name} via CLI: {e}")
        else:  # API mode
            try:
                response = requests.post(
                    f"{self.ollama_url}/pull",
                    json={"name": model_name},
                    stream=True,  # Stream the response to handle progress updates
                )
                response.raise_for_status()
                
                # Process the streaming response to track progress
                for line in response.iter_lines():
                    if line:
                        progress_data = json.loads(line)
                        if "status" in progress_data:
                            logger.debug(f"Pull progress: {progress_data}")
                
                logger.info(f"Successfully pulled model: {model_name}")
            except (requests.RequestException, json.JSONDecodeError) as e:
                logger.error(f"Failed to pull model {model_name} via API: {e}")
                raise RuntimeError(f"Failed to pull model {model_name} via API: {e}")

    def unload_model(self, model_name: str) -> None:
        """Unload a model from Ollama.

        Args:
            model_name: Name of the model to unload.
        """
        if self.mode == OllamaMode.CLI:
            try:
                # Ollama doesn't have a direct 'unload' command, but we can use 'rm' to remove the model
                # This effectively unloads it from memory
                subprocess.run(
                    [self.ollama_path, "rm", model_name],
                    check=True,
                )
                logger.info(f"Successfully unloaded model: {model_name}")
            except subprocess.SubprocessError as e:
                logger.error(f"Failed to unload model {model_name} via CLI: {e}")
                raise RuntimeError(f"Failed to unload model {model_name} via CLI: {e}")
        else:  # API mode
            try:
                response = requests.delete(f"{self.ollama_url}/delete", json={"name": model_name})
                response.raise_for_status()
                logger.info(f"Successfully unloaded model: {model_name}")
            except requests.RequestException as e:
                logger.error(f"Failed to unload model {model_name} via API: {e}")
                raise RuntimeError(f"Failed to unload model {model_name} via API: {e}")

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
        if self.mode == OllamaMode.CLI:
            cmd = [self.ollama_path, "run", model_name, "--json"]
            
            if system_prompt:
                cmd.extend(["--system", system_prompt])
            
            cmd.extend(["--temperature", str(temperature)])
            
            if max_tokens:
                cmd.extend(["--num-predict", str(max_tokens)])
            
            try:
                process = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                
                stdout, stderr = process.communicate(input=prompt)
                
                if process.returncode != 0:
                    logger.error(f"Model run failed via CLI: {stderr}")
                    raise RuntimeError(f"Model run failed via CLI: {stderr}")
                
                # Parse JSON responses (Ollama outputs multiple JSON objects)
                responses = [json.loads(line) for line in stdout.strip().split("\n") if line]
                
                # The last response contains the final metrics
                final_response = responses[-1] if responses else {}
                
                return final_response
            except (subprocess.SubprocessError, json.JSONDecodeError) as e:
                logger.error(f"Failed to run model {model_name} via CLI: {e}")
                raise RuntimeError(f"Failed to run model {model_name} via CLI: {e}")
        else:  # API mode
            try:
                # Prepare request payload
                payload = {
                    "model": model_name,
                    "prompt": prompt,
                    "temperature": temperature,
                    "stream": False,  # We want the complete response at once
                }
                
                if system_prompt:
                    payload["system"] = system_prompt
                
                if max_tokens:
                    payload["num_predict"] = max_tokens
                
                # Make API request
                response = requests.post(f"{self.ollama_url}/generate", json=payload)
                response.raise_for_status()
                
                # Process response
                response_data = response.json()
                
                # Transform API response to match CLI format for consistency
                final_response = {
                    "model": model_name,
                    "created_at": response_data.get("created_at", ""),
                    "response": response_data.get("response", ""),
                    "done": True,
                    "context": response_data.get("context", []),
                    "total_duration": response_data.get("total_duration", 0),
                    "load_duration": response_data.get("load_duration", 0),
                    "prompt_eval_count": response_data.get("prompt_eval_count", 0),
                    "prompt_eval_duration": response_data.get("prompt_eval_duration", 0),
                    "eval_count": response_data.get("eval_count", 0),
                    "eval_duration": response_data.get("eval_duration", 0),
                }
                
                return final_response
            except (requests.RequestException, json.JSONDecodeError) as e:
                logger.error(f"Failed to run model {model_name} via API: {e}")
                raise RuntimeError(f"Failed to run model {model_name} via API: {e}")