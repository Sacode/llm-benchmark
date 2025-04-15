"""Command line interface for benchmark analysis."""

import logging
from pathlib import Path

import click

from .analyze_benchmark import main as analyze_benchmark
from .constants import DEFAULT_RESULTS_DIR


@click.command()
@click.option(
    "--results-dir",
    type=str,
    default=DEFAULT_RESULTS_DIR,
    help="Path to directory containing benchmark results"
)
@click.option(
    "--verbose",
    is_flag=True,
    help="Enable verbose logging"
)
def main(results_dir: str, verbose: bool):
    """Entry point for CLI."""
    # Configure logging
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    # Convert to absolute path and ensure it exists
    results_dir = Path(results_dir).absolute()
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Run analysis with the specified results directory
    analyze_benchmark(str(results_dir))

if __name__ == "__main__":
    main()