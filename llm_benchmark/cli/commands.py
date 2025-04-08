"""CLI commands for LLM Benchmark."""

import sys

import click

from . import cli
from llm_benchmark.controller.benchmark_controller import BenchmarkController
from .cli_app import CLIError
from .types import (
    BenchmarkRunSummary,
    DownloadSummaryResult,
    ModelListResult,
    ProfileListResult,
)


def _print_profile_list(result: ProfileListResult) -> None:
    click.echo("\nAvailable profiles:")
    for p in result.profiles:
        click.echo(f"- {p.name}{' (default)' if p.is_default else ''}")
        click.echo(f"  Models: {', '.join(p.models)}")
        click.echo(f"  Prompts: {p.prompts_count} prompts")
        click.echo(f"  Runs per model: {p.runs_per_model}")
        click.echo(f"  Report name: {p.report_name}")
        click.echo("")
    click.echo("Common settings:")
    click.echo(f"  Output directory: {result.output_dir}")
    click.echo(f"  Ollama path: {result.ollama_path}")


def _print_benchmark_results(result: BenchmarkRunSummary) -> None:
    click.echo(f"Using profile: {result.profile_name}")
    click.echo("Common settings:")
    click.echo(f"  Output directory: {result.output_dir}")
    click.echo(f"  Ollama path: {result.ollama_path}")
    click.echo("\nBenchmark completed successfully!")
    click.echo(f"Models tested: {', '.join(result.models_tested)}")
    click.echo(f"Total benchmark duration: {result.total_duration:.2f} seconds")
    click.echo("\nReports generated:")

    for report_type, report_path in result.report_files.model_dump(
        exclude_none=True
    ).items():
        click.echo(f"- {report_type.capitalize()} report: {report_path}")

    if result.prompt_analysis is not None:
        click.echo(
            f"\nPrompt processing scaling: y = {result.prompt_analysis.coefficient_a:.4f} * "
            f"x^{result.prompt_analysis.exponent_b:.4f}, R² = {result.prompt_analysis.r_squared:.4f}"
        )

    if result.response_analysis is not None:
        click.echo(
            f"Response generation scaling: y = {result.response_analysis.coefficient_a:.4f} * "
            f"x^{result.response_analysis.exponent_b:.4f}, R² = {result.response_analysis.r_squared:.4f}"
        )


def _print_model_list(result: ModelListResult) -> None:
    click.echo("\nAvailable models:")
    for model in result.models:
        click.echo(f"- {model.name} ({model.size}, modified: {model.modified})")


def _print_download_summary(result: DownloadSummaryResult) -> None:
    click.echo("\nDownload Summary:")
    click.echo(
        f"  Downloaded: {', '.join(result.downloaded) if result.downloaded else 'None'}"
    )
    click.echo(
        f"  Skipped (already present): {', '.join(result.skipped) if result.skipped else 'None'}"
    )
    click.echo(f"  Failed: {', '.join(result.failed) if result.failed else 'None'}")


@cli.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="config.yaml",
    help="Path to configuration file",
)
@click.option(
    "--profile",
    "-p",
    help="Profile to use from configuration (default: the default_profile in config)",
)
@click.option("--list-profiles", is_flag=True, help="List available profiles and exit")
@click.option("--mock", is_flag=True, help="Use mock Ollama interface for testing")
def run(config: str, profile: str | None, list_profiles: bool, mock: bool) -> None:
    """Run benchmark or list profiles."""
    controller = BenchmarkController()
    try:
        if list_profiles:
            result = controller.list_profiles(config)
            _print_profile_list(result)
        else:
            result = controller.run_benchmark(config, profile, mock)
            _print_benchmark_results(result)
    except CLIError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="config.yaml",
    help="Path to configuration file",
)
def list_profiles(config: str) -> None:
    """List benchmark profiles."""
    controller = BenchmarkController()
    try:
        result = controller.list_profiles(config)
        _print_profile_list(result)
    except CLIError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="config.yaml",
    help="Path to configuration file",
)
@click.option("--mock", is_flag=True, help="Use mock Ollama interface for testing")
def list_models(config: str, mock: bool) -> None:
    """List models from Ollama."""
    controller = BenchmarkController()
    try:
        result = controller.list_models(config, mock)
        _print_model_list(result)
    except CLIError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option("--profile", "-p", required=True, help="Profile name from configuration")
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="config.yaml",
    help="Path to configuration file",
)
@click.option("--mock", is_flag=True, help="Use mock Ollama interface for testing")
def download_models(profile: str, config: str, mock: bool) -> None:
    """Download models for a profile."""
    controller = BenchmarkController()
    try:
        result = controller.download_models(profile, config, mock)
        _print_download_summary(result)
    except CLIError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
