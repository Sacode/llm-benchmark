"""
Test script for ModelManager with different OllamaInterface modes.

This script tests the ModelManager with both CLI and API modes of the OllamaInterface.
"""

import argparse
import logging

# Add the project root to the Python path
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from llm_benchmark.models.model_manager import ModelManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def test_list_models(cli_manager: ModelManager, api_manager: ModelManager) -> None:
    """
    Test listing models with ModelManager in both CLI and API modes.

    Args:
    ----
        cli_manager: ModelManager instance with CLI mode
        api_manager: ModelManager instance with API mode

    """
    logger.info("Testing list_models with ModelManager...")

    # Get models from CLI manager
    try:
        cli_models = cli_manager.list_models()
        logger.info(f"CLI mode - Found {len(cli_models)} models")
        for model in cli_models[:3]:  # Show first 3 models only
            logger.info(f"  - {getattr(model, 'name', 'Unknown')}")
        if len(cli_models) > 3:
            logger.info(f"  - ... and {len(cli_models) - 3} more")
    except Exception as e:
        logger.error(f"CLI mode - Failed to list models: {e}")
        cli_models = []

    # Get models from API manager
    try:
        api_models = api_manager.list_models()
        logger.info(f"API mode - Found {len(api_models)} models")
        for model in api_models[:3]:  # Show first 3 models only
            logger.info(f"  - {getattr(model, 'name', 'Unknown')}")
        if len(api_models) > 3:
            logger.info(f"  - ... and {len(api_models) - 3} more")
    except Exception as e:
        logger.error(f"API mode - Failed to list models: {e}")
        api_models = []

    # Compare results
    if cli_models and api_models:
        # Check if the same models are available in both modes
        cli_model_names = {
            getattr(model, "name", None)
            for model in cli_models
            if getattr(model, "name", None)
        }
        api_model_names = {
            getattr(model, "name", None)
            for model in api_models
            if getattr(model, "name", None)
        }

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
    cli_manager: ModelManager, api_manager: ModelManager, model_name: str, prompt: str
) -> None:
    """
    Test running a model with ModelManager in both CLI and API modes.

    Args:
    ----
        cli_manager: ModelManager instance with CLI mode
        api_manager: ModelManager instance with API mode
        model_name: Name of the model to run
        prompt: Prompt to send to the model

    """
    logger.info(f"Testing run_model with ModelManager using model '{model_name}'...")

    # Run model with CLI manager
    try:
        logger.info(f"CLI mode - Running model with prompt: '{prompt}'")
        start_time = time.time()
        cli_response = cli_manager.run_model(
            model_name=model_name, prompt=prompt, temperature=0.7, max_tokens=100
        )
        cli_duration = time.time() - start_time

        logger.info(f"CLI mode - Response received in {cli_duration:.2f} seconds")
        logger.info(
            f"CLI mode - Response: '{getattr(cli_response, 'response', '')[:100]}...'"
        )
        logger.info(
            "CLI mode - Metrics: "
            f"eval_count={getattr(cli_response, 'eval_count', 'N/A')}, "
            f"total_duration={getattr(cli_response, 'total_duration', 'N/A')}"
        )
    except Exception as e:
        logger.error(f"CLI mode - Failed to run model: {e}")
        cli_response = None

    # Run model with API manager
    try:
        logger.info(f"API mode - Running model with prompt: '{prompt}'")
        start_time = time.time()
        api_response = api_manager.run_model(
            model_name=model_name, prompt=prompt, temperature=0.7, max_tokens=100
        )
        api_duration = time.time() - start_time

        logger.info(f"API mode - Response received in {api_duration:.2f} seconds")
        logger.info(
            f"API mode - Response: '{getattr(api_response, 'response', '')[:100]}...'"
        )
        logger.info(
            "API mode - Metrics: "
            f"eval_count={getattr(api_response, 'eval_count', 'N/A')}, "
            f"total_duration={getattr(api_response, 'total_duration', 'N/A')}"
        )
    except Exception as e:
        logger.error(f"API mode - Failed to run model: {e}")
        api_response = None

    # Compare results
    if cli_response and api_response:
        # Check if both responses have the same structure
        cli_keys = set(cli_response.model_dump().keys())
        api_keys = set(api_response.model_dump().keys())

        common_keys = cli_keys.intersection(api_keys)
        cli_only_keys = cli_keys - api_keys
        api_only_keys = api_keys - cli_keys

        logger.info(f"Common response fields in both modes: {len(common_keys)}")
        if cli_only_keys:
            logger.warning(f"Response fields only in CLI mode: {cli_only_keys}")
        if api_only_keys:
            logger.warning(f"Response fields only in API mode: {api_only_keys}")

    logger.info("run_model test completed")


def test_load_unload_model(
    cli_manager: ModelManager, api_manager: ModelManager, model_name: str
) -> None:
    """
    Test loading and unloading a model with ModelManager in both CLI and API modes.

    Args:
    ----
        cli_manager: ModelManager instance with CLI mode
        api_manager: ModelManager instance with API mode
        model_name: Name of the model to load and unload

    """
    logger.info(
        f"Testing load_model and unload_model with ModelManager "
        f"using model '{model_name}'..."
    )

    # Load model with CLI manager
    try:
        logger.info(f"CLI mode - Loading model '{model_name}'")
        start_time = time.time()
        cli_model_info = cli_manager.load_model(model_name)
        cli_duration = time.time() - start_time

        logger.info(f"CLI mode - Model loaded in {cli_duration:.2f} seconds")
        logger.info(f"CLI mode - Model info: {cli_model_info}")
        cli_load_success = True
    except Exception as e:
        logger.error(f"CLI mode - Failed to load model: {e}")
        cli_load_success = False

    # Load model with API manager
    try:
        logger.info(f"API mode - Loading model '{model_name}'")
        start_time = time.time()
        api_model_info = api_manager.load_model(model_name)
        api_duration = time.time() - start_time

        logger.info(f"API mode - Model loaded in {api_duration:.2f} seconds")
        logger.info(f"API mode - Model info: {api_model_info}")
        api_load_success = True
    except Exception as e:
        logger.error(f"API mode - Failed to load model: {e}")
        api_load_success = False

    # Compare load results
    if cli_load_success and api_load_success:
        logger.info("Model loaded successfully in both modes")
    elif cli_load_success:
        logger.warning("Model loaded successfully only in CLI mode")
    elif api_load_success:
        logger.warning("Model loaded successfully only in API mode")
    else:
        logger.error("Failed to load model in both modes")

    # Unload model with CLI manager
    if cli_load_success:
        try:
            logger.info(f"CLI mode - Unloading model '{model_name}'")
            cli_manager.unload_model(model_name)
            logger.info("CLI mode - Model unloaded successfully")
            cli_unload_success = True
        except Exception as e:
            logger.error(f"CLI mode - Failed to unload model: {e}")
            cli_unload_success = False
    else:
        cli_unload_success = False

    # Unload model with API manager
    if api_load_success:
        try:
            logger.info(f"API mode - Unloading model '{model_name}'")
            api_manager.unload_model(model_name)
            logger.info("API mode - Model unloaded successfully")
            api_unload_success = True
        except Exception as e:
            logger.error(f"API mode - Failed to unload model: {e}")
            api_unload_success = False
    else:
        api_unload_success = False

    # Compare unload results
    if cli_unload_success and api_unload_success:
        logger.info("Model unloaded successfully in both modes")
    elif cli_unload_success:
        logger.warning("Model unloaded successfully only in CLI mode")
    elif api_unload_success:
        logger.warning("Model unloaded successfully only in API mode")
    else:
        logger.error("Failed to unload model in both modes")

    logger.info("load_model and unload_model test completed")


def main() -> None:
    """Run the tests."""
    parser = argparse.ArgumentParser(
        description="Test ModelManager with different OllamaInterface modes"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="qwen2.5:0.5b-instruct-q4_K_M",
        help="Model to use for testing (default: qwen2.5:0.5b-instruct-q4_K_M)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Explain what is a large language model in one sentence.",
        help="Prompt to use for testing",
    )
    parser.add_argument(
        "--ollama-path",
        type=str,
        default="ollama",
        help="Path to Ollama CLI executable",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default="http://localhost:11434/api",
        help="URL to Ollama API service",
    )
    parser.add_argument(
        "--skip-load-unload",
        action="store_true",
        help="Skip testing the load_model and unload_model methods",
    )

    args = parser.parse_args()

    logger.info("Starting ModelManager tests with different OllamaInterface modes")
    logger.info(f"Using model: {args.model}")
    logger.info(f"Using prompt: {args.prompt}")

    # Create ModelManager instances for both modes
    try:
        cli_config = {"mode": "cli", "path": args.ollama_path, "url": args.ollama_url}
        cli_manager = ModelManager(ollama_config=cli_config)
        logger.info("ModelManager with CLI mode initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize ModelManager with CLI mode: {e}")
        return

    try:
        api_config = {"mode": "api", "path": args.ollama_path, "url": args.ollama_url}
        api_manager = ModelManager(ollama_config=api_config)
        logger.info("ModelManager with API mode initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize ModelManager with API mode: {e}")
        return

    # Run tests
    test_list_models(cli_manager, api_manager)
    test_run_model(cli_manager, api_manager, args.model, args.prompt)

    if not args.skip_load_unload:
        test_load_unload_model(cli_manager, api_manager, args.model)
    else:
        logger.info("Skipping load_model and unload_model test")

    logger.info("All tests completed")


if __name__ == "__main__":
    main()
