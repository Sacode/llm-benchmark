"""Command line interface for benchmark analysis."""

import logging
from pathlib import Path

import click

from llm_benchmark.analyzer.analyze_benchmark import main as analyze_benchmark
from llm_benchmark.analyzer.constants import DEFAULT_RESULTS_DIR


@click.command()
@click.option(
    "--results-dir",
    type=str,
    default=DEFAULT_RESULTS_DIR,
    help="Path to directory containing benchmark results",
)
@click.option("--verbose", is_flag=True, help="Enable verbose logging")
def main(results_dir: str | Path, verbose: bool) -> None:
    """Entry point for CLI."""
    # Configure logging
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Convert to absolute path and ensure it exists
    results_dir = Path(results_dir).absolute()
    results_dir.mkdir(parents=True, exist_ok=True)

    # Run analysis with the specified results directory
    analyze_benchmark(results_dir)


if __name__ == "__main__":
    main()
