"""
Script to run all Ollama interface tests.

This script runs both the OllamaInterface and ModelManager tests.
"""

import argparse
import logging
import os
import subprocess
import sys

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Run all Ollama interface tests."""
    parser = argparse.ArgumentParser(description="Run all Ollama interface tests")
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
        "--skip-pull", action="store_true", help="Skip testing the pull_model method"
    )
    parser.add_argument(
        "--skip-unload",
        action="store_true",
        help="Skip testing the unload_model method",
    )
    parser.add_argument(
        "--skip-load-unload",
        action="store_true",
        help="Skip testing the load_model and unload_model methods",
    )
    parser.add_argument(
        "--test",
        type=str,
        choices=["all", "interface", "manager"],
        default="all",
        help="Which tests to run (default: all)",
    )

    args = parser.parse_args()

    # Get the directory of this script
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Build common command arguments
    common_args = [
        f"--model={args.model}",
        f"--prompt={args.prompt}",
        f"--ollama-path={args.ollama_path}",
        f"--ollama-url={args.ollama_url}",
    ]

    # Run OllamaInterface tests
    if args.test in ["all", "interface"]:
        logger.info("Running OllamaInterface tests...")
        interface_args = common_args.copy()
        if args.skip_pull:
            interface_args.append("--skip-pull")
        if args.skip_unload:
            interface_args.append("--skip-unload")

        interface_cmd = [
            sys.executable,
            os.path.join(script_dir, "test_ollama_interface.py"),
            *interface_args,
        ]

        try:
            logger.info(f"Executing: {' '.join(interface_cmd)}")
            subprocess.run(interface_cmd, check=True)  # noqa: S603
            logger.info("OllamaInterface tests completed successfully")
        except subprocess.CalledProcessError as e:
            logger.error(f"OllamaInterface tests failed with exit code {e.returncode}")

    # Run ModelManager tests
    if args.test in ["all", "manager"]:
        logger.info("Running ModelManager tests...")
        manager_args = common_args.copy()
        if args.skip_load_unload:
            manager_args.append("--skip-load-unload")

        manager_cmd = [
            sys.executable,
            os.path.join(script_dir, "test_model_manager.py"),
            *manager_args,
        ]

        try:
            logger.info(f"Executing: {' '.join(manager_cmd)}")
            subprocess.run(manager_cmd, check=True)  # noqa: S603
            logger.info("ModelManager tests completed successfully")
        except subprocess.CalledProcessError as e:
            logger.error(f"ModelManager tests failed with exit code {e.returncode}")

    logger.info("All requested tests completed")


if __name__ == "__main__":
    main()
