"""
LLM Benchmark main module.

This module provides the main entry point for the LLM Benchmark CLI.
"""

import logging
import sys

from llm_benchmark.cli import cli

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)

if __name__ == "__main__":
    cli()
