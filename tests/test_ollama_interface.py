"""Test script for OllamaInterface.

This script tests the OllamaInterface in both CLI and API modes.
"""

import argparse
import json
import logging
import sys
import time
from typing import Dict, Any, List

# Add the project root to the Python path
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.ollama.ollama_interface import OllamaInterface, OllamaMode

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


def test_list_models(cli_interface: OllamaInterface, api_interface: OllamaInterface) -> None:
    """Test listing models in both CLI and API modes.
    
    Args:
        cli_interface: OllamaInterface instance in CLI mode
        api_interface: OllamaInterface instance in API mode
    """
    logger.info("Testing list_models...")
    
    # Get models from CLI interface
    try:
        cli_models = cli_interface.list_models()
        logger.info(f"CLI mode - Found {len(cli_models)} models")
        for model in cli_models[:3]:  # Show first 3 models only to avoid cluttering the output
            logger.info(f"  - {model.get('name', 'Unknown')}")
        if len(cli_models) > 3:
            logger.info(f"  - ... and {len(cli_models) - 3} more")
    except Exception as e:
        logger.error(f"CLI mode - Failed to list models: {e}")
        cli_models = []
    
    # Get models from API interface
    try:
        api_models = api_interface.list_models()
        logger.info(f"API mode - Found {len(api_models)} models")
        for model in api_models[:3]:  # Show first 3 models only
            logger.info(f"  - {model.get('name', 'Unknown')}")
        if len(api_models) > 3:
            logger.info(f"  - ... and {len(api_models) - 3} more")
    except Exception as e:
        logger.error(f"API mode - Failed to list models: {e}")
        api_models = []
    
    # Compare results
    if cli_models and api_models:
        # Check if the same models are available in both modes
        cli_model_names = {model.get('name') for model in cli_models if model.get('name')}
        api_model_names = {model.get('name') for model in api_models if model.get('name')}
        
        common_models = cli_model_names.intersection(api_model_names)
        cli_only_models = cli_model_names - api_model_names
        api_only_models = api_model_names - cli_model_names
        
        logger.info(f"Common models in both modes: {len(common_models)}")
        if cli_only_models:
            logger.warning(f"Models only in CLI mode: {cli_only_models}")
        if api_only_models:
            logger.warning(f"Models only in API mode: {api_only_models}")
    
    logger.info("list_models test completed")


def test_run_model(
    cli_interface: OllamaInterface, 
    api_interface: OllamaInterface,
    model_name: str,
    prompt: str
) -> None:
    """Test running a model with a prompt in both CLI and API modes.
    
    Args:
        cli_interface: OllamaInterface instance in CLI mode
        api_interface: OllamaInterface instance in API mode
        model_name: Name of the model to run
        prompt: Prompt to send to the model
    """
    logger.info(f"Testing run_model with model '{model_name}'...")
    
    # Run model with CLI interface
    try:
        logger.info(f"CLI mode - Running model with prompt: '{prompt}'")
        start_time = time.time()
        cli_response = cli_interface.run_model(
            model_name=model_name,
            prompt=prompt,
            temperature=0.7,
            max_tokens=100
        )
        cli_duration = time.time() - start_time
        
        logger.info(f"CLI mode - Response received in {cli_duration:.2f} seconds")
        logger.info(f"CLI mode - Response: '{cli_response.get('response', '')[:100]}...'")
        logger.info(f"CLI mode - Metrics: eval_count={cli_response.get('eval_count', 'N/A')}, "
                   f"total_duration={cli_response.get('total_duration', 'N/A')}")
    except Exception as e:
        logger.error(f"CLI mode - Failed to run model: {e}")
        cli_response = None
    
    # Run model with API interface
    try:
        logger.info(f"API mode - Running model with prompt: '{prompt}'")
        start_time = time.time()
        api_response = api_interface.run_model(
            model_name=model_name,
            prompt=prompt,
            temperature=0.7,
            max_tokens=100
        )
        api_duration = time.time() - start_time
        
        logger.info(f"API mode - Response received in {api_duration:.2f} seconds")
        logger.info(f"API mode - Response: '{api_response.get('response', '')[:100]}...'")
        logger.info(f"API mode - Metrics: eval_count={api_response.get('eval_count', 'N/A')}, "
                   f"total_duration={api_response.get('total_duration', 'N/A')}")
    except Exception as e:
        logger.error(f"API mode - Failed to run model: {e}")
        api_response = None
    
    # Compare results
    if cli_response and api_response:
        # Check if both responses have the same structure
        cli_keys = set(cli_response.keys())
        api_keys = set(api_response.keys())
        
        common_keys = cli_keys.intersection(api_keys)
        cli_only_keys = cli_keys - api_keys
        api_only_keys = api_keys - cli_keys
        
        logger.info(f"Common response fields in both modes: {len(common_keys)}")
        if cli_only_keys:
            logger.warning(f"Response fields only in CLI mode: {cli_only_keys}")
        if api_only_keys:
            logger.warning(f"Response fields only in API mode: {api_only_keys}")
    
    logger.info("run_model test completed")


def test_pull_model(
    cli_interface: OllamaInterface, 
    api_interface: OllamaInterface,
    model_name: str
) -> None:
    """Test pulling a model in both CLI and API modes.
    
    Args:
        cli_interface: OllamaInterface instance in CLI mode
        api_interface: OllamaInterface instance in API mode
        model_name: Name of the model to pull
    """
    logger.info(f"Testing pull_model with model '{model_name}'...")
    
    # Pull model with CLI interface
    try:
        logger.info(f"CLI mode - Pulling model '{model_name}'")
        start_time = time.time()
        cli_interface.pull_model(model_name)
        cli_duration = time.time() - start_time
        logger.info(f"CLI mode - Model pulled in {cli_duration:.2f} seconds")
        cli_success = True
    except Exception as e:
        logger.error(f"CLI mode - Failed to pull model: {e}")
        cli_success = False
    
    # Pull model with API interface
    try:
        logger.info(f"API mode - Pulling model '{model_name}'")
        start_time = time.time()
        api_interface.pull_model(model_name)
        api_duration = time.time() - start_time
        logger.info(f"API mode - Model pulled in {api_duration:.2f} seconds")
        api_success = True
    except Exception as e:
        logger.error(f"API mode - Failed to pull model: {e}")
        api_success = False
    
    # Compare results
    if cli_success and api_success:
        logger.info("Model pulled successfully in both modes")
    elif cli_success:
        logger.warning("Model pulled successfully only in CLI mode")
    elif api_success:
        logger.warning("Model pulled successfully only in API mode")
    else:
        logger.error("Failed to pull model in both modes")
    
    logger.info("pull_model test completed")


def test_unload_model(
    cli_interface: OllamaInterface, 
    api_interface: OllamaInterface,
    model_name: str
) -> None:
    """Test unloading a model in both CLI and API modes.
    
    Args:
        cli_interface: OllamaInterface instance in CLI mode
        api_interface: OllamaInterface instance in API mode
        model_name: Name of the model to unload
    """
    logger.info(f"Testing unload_model with model '{model_name}'...")
    
    # Unload model with CLI interface
    try:
        logger.info(f"CLI mode - Unloading model '{model_name}'")
        cli_interface.unload_model(model_name)
        logger.info("CLI mode - Model unloaded successfully")
        cli_success = True
    except Exception as e:
        logger.error(f"CLI mode - Failed to unload model: {e}")
        cli_success = False
    
    # Unload model with API interface
    try:
        logger.info(f"API mode - Unloading model '{model_name}'")
        api_interface.unload_model(model_name)
        logger.info("API mode - Model unloaded successfully")
        api_success = True
    except Exception as e:
        logger.error(f"API mode - Failed to unload model: {e}")
        api_success = False
    
    # Compare results
    if cli_success and api_success:
        logger.info("Model unloaded successfully in both modes")
    elif cli_success:
        logger.warning("Model unloaded successfully only in CLI mode")
    elif api_success:
        logger.warning("Model unloaded successfully only in API mode")
    else:
        logger.error("Failed to unload model in both modes")
    
    logger.info("unload_model test completed")


def main():
    """Main function to run the tests."""
    parser = argparse.ArgumentParser(description='Test OllamaInterface in CLI and API modes')
    parser.add_argument('--model', type=str, default='qwen2.5:0.5b-instruct-q4_K_M',
                        help='Model to use for testing (default: qwen2.5:0.5b-instruct-q4_K_M)')
    parser.add_argument('--prompt', type=str, default='Explain what is a large language model in one sentence.',
                        help='Prompt to use for testing')
    parser.add_argument('--ollama-path', type=str, default='ollama',
                        help='Path to Ollama CLI executable')
    parser.add_argument('--ollama-url', type=str, default='http://localhost:11434/api',
                        help='URL to Ollama API service')
    parser.add_argument('--skip-pull', action='store_true',
                        help='Skip testing the pull_model method')
    parser.add_argument('--skip-unload', action='store_true',
                        help='Skip testing the unload_model method')
    
    args = parser.parse_args()
    
    logger.info("Starting OllamaInterface tests")
    logger.info(f"Using model: {args.model}")
    logger.info(f"Using prompt: {args.prompt}")
    
    # Create OllamaInterface instances for both modes
    try:
        cli_interface = OllamaInterface(
            mode=OllamaMode.CLI,
            ollama_path=args.ollama_path,
            ollama_url=args.ollama_url
        )
        logger.info("CLI interface initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize CLI interface: {e}")
        return
    
    try:
        api_interface = OllamaInterface(
            mode=OllamaMode.API,
            ollama_path=args.ollama_path,
            ollama_url=args.ollama_url
        )
        logger.info("API interface initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize API interface: {e}")
        return
    
    # Run tests
    test_list_models(cli_interface, api_interface)
    test_run_model(cli_interface, api_interface, args.model, args.prompt)
    
    if not args.skip_pull:
        test_pull_model(cli_interface, api_interface, args.model)
    else:
        logger.info("Skipping pull_model test")
    
    if not args.skip_unload:
        test_unload_model(cli_interface, api_interface, args.model)
    else:
        logger.info("Skipping unload_model test")
    
    logger.info("All tests completed")


if __name__ == "__main__":
    main()