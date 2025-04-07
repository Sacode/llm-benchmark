"""Test script for OllamaInterface API mode.

This script tests the OllamaInterface in API mode only.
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


def test_list_models(api_interface: OllamaInterface) -> None:
    """Test listing models in API mode.
    
    Args:
        api_interface: OllamaInterface instance in API mode
    """
    logger.info("Testing list_models...")
    
    try:
        models = api_interface.list_models()
        logger.info(f"API mode - Found {len(models)} models")
        for model in models[:5]:  # Show first 5 models only
            logger.info(f"  - {model.get('name', 'Unknown')}")
        if len(models) > 5:
            logger.info(f"  - ... and {len(models) - 5} more")
        return True
    except Exception as e:
        logger.error(f"API mode - Failed to list models: {e}")
        return False


def test_run_model(
    api_interface: OllamaInterface,
    model_name: str,
    prompt: str
) -> None:
    """Test running a model with a prompt in API mode.
    
    Args:
        api_interface: OllamaInterface instance in API mode
        model_name: Name of the model to run
        prompt: Prompt to send to the model
    """
    logger.info(f"Testing run_model with model '{model_name}'...")
    
    try:
        logger.info(f"API mode - Running model with prompt: '{prompt}'")
        start_time = time.time()
        response = api_interface.run_model(
            model_name=model_name,
            prompt=prompt,
            temperature=0.7,
            max_tokens=100
        )
        duration = time.time() - start_time
        
        logger.info(f"API mode - Response received in {duration:.2f} seconds")
        logger.info(f"API mode - Response: '{response.get('response', '')[:100]}...'")
        logger.info(f"API mode - Metrics: eval_count={response.get('eval_count', 'N/A')}, "
                   f"total_duration={response.get('total_duration', 'N/A')}")
        return True
    except Exception as e:
        logger.error(f"API mode - Failed to run model: {e}")
        return False


def test_pull_model(
    api_interface: OllamaInterface,
    model_name: str
) -> None:
    """Test pulling a model in API mode.
    
    Args:
        api_interface: OllamaInterface instance in API mode
        model_name: Name of the model to pull
    """
    logger.info(f"Testing pull_model with model '{model_name}'...")
    
    try:
        logger.info(f"API mode - Pulling model '{model_name}'")
        start_time = time.time()
        api_interface.pull_model(model_name)
        duration = time.time() - start_time
        logger.info(f"API mode - Model pulled in {duration:.2f} seconds")
        return True
    except Exception as e:
        logger.error(f"API mode - Failed to pull model: {e}")
        return False


def test_unload_model(
    api_interface: OllamaInterface,
    model_name: str
) -> None:
    """Test unloading a model in API mode.
    
    Args:
        api_interface: OllamaInterface instance in API mode
        model_name: Name of the model to unload
    """
    logger.info(f"Testing unload_model with model '{model_name}'...")
    
    try:
        logger.info(f"API mode - Unloading model '{model_name}'")
        api_interface.unload_model(model_name)
        logger.info("API mode - Model unloaded successfully")
        return True
    except Exception as e:
        logger.error(f"API mode - Failed to unload model: {e}")
        return False


def main():
    """Main function to run the tests."""
    parser = argparse.ArgumentParser(description='Test OllamaInterface in API mode')
    parser.add_argument('--model', type=str, default='qwen2.5:0.5b-instruct-q4_K_M',
                        help='Model to use for testing (default: qwen2.5:0.5b-instruct-q4_K_M)')
    parser.add_argument('--prompt', type=str, default='Explain what is a large language model in one sentence.',
                        help='Prompt to use for testing')
    parser.add_argument('--ollama-url', type=str, default='http://localhost:11434/api',
                        help='URL to Ollama API service')
    parser.add_argument('--skip-pull', action='store_true',
                        help='Skip testing the pull_model method')
    parser.add_argument('--skip-unload', action='store_true',
                        help='Skip testing the unload_model method')
    
    args = parser.parse_args()
    
    logger.info("Starting OllamaInterface API mode tests")
    logger.info(f"Using model: {args.model}")
    logger.info(f"Using prompt: {args.prompt}")
    logger.info(f"Using Ollama API URL: {args.ollama_url}")
    
    # Create OllamaInterface instance for API mode
    try:
        api_interface = OllamaInterface(
            mode=OllamaMode.API,
            ollama_url=args.ollama_url
        )
        logger.info("API interface initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize API interface: {e}")
        return 1
    
    # Run tests
    success = True
    
    # Test list_models
    if not test_list_models(api_interface):
        success = False
    
    # Test run_model
    if not test_run_model(api_interface, args.model, args.prompt):
        success = False
    
    # Test pull_model
    if not args.skip_pull:
        if not test_pull_model(api_interface, args.model):
            success = False
    else:
        logger.info("Skipping pull_model test")
    
    # Test unload_model
    if not args.skip_unload:
        if not test_unload_model(api_interface, args.model):
            success = False
    else:
        logger.info("Skipping unload_model test")
    
    if success:
        logger.info("All tests completed successfully")
        return 0
    else:
        logger.error("Some tests failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())