"""Command line interface for LLM Benchmark."""

import asyncio
import datetime
import json
import logging
import os

import click

from llm_benchmark.analyzer.analyze_benchmark import main as analyze_benchmark
from llm_benchmark.benchmark.benchmark_suite import run_all
from llm_benchmark.benchmark.models import BenchmarkSuiteResult
from llm_benchmark.config import BenchmarkConfig

logger: logging.Logger = logging.getLogger(__name__)


@click.group()
def cli() -> None:
    """LLM Benchmark CLI."""
    pass


@cli.command()
@click.option(
    "--config",
    type=click.Path(exists=True),
    default="config.yaml",
    help="Path to config file",
)
def list_profiles(config: str) -> None:
    """List available benchmark profiles."""
    cfg = BenchmarkConfig.load_from_yaml(config)
    profiles = cfg.list_profiles()

    click.echo("Available profiles:")
    for name, desc in profiles.items():
        click.echo(f"  {name}: {desc}")


@cli.command()
@click.option(
    "--config",
    type=click.Path(exists=True),
    default="config.yaml",
    help="Path to config file",
)
def list_models(config: str) -> None:
    """List available models."""
    cfg = BenchmarkConfig.load_from_yaml(config)
    models = cfg.list_models()

    click.echo("Available models:")
    for model_id, desc in models.items():
        click.echo(f"  {model_id}: {desc}")


@cli.command()
@click.option(
    "--config",
    type=click.Path(exists=True),
    default="config.yaml",
    help="Path to config file",
)
@click.option("--profile", type=str, help="Profile name to run")
@click.option(
    "--dryrun",
    type=bool,
    default=False,
    is_flag=True,
    help="Don't actually run the benchmark",
)
def run(config: str, profile: str | None, dryrun: bool = False) -> None:
    """Run benchmark for a profile."""
    cfg = BenchmarkConfig.load_from_yaml(config)
    profile_cfg, profile_name = cfg.get_profile(profile)

    # Get models for the profile's family
    models = cfg.get_profile_model_definitions(profile)

    # Get run config
    run_cfg = cfg.get_run_config(profile_cfg.run_config)

    # Merge engine args with defaults
    engine_args = {**cfg.default_vllm_engine_args, **profile_cfg.vllm_engine_args}

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_results_path = os.path.join(cfg.output_dir, timestamp)
    os.makedirs(output_results_path, exist_ok=True)

    # Run the benchmark
    click.echo(f"Running benchmark for profile: {profile_name}")
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    async def run_benchmark() -> BenchmarkSuiteResult:
        try:
            return await run_all(
                models=models,
                context_lengths=run_cfg.context_lengths,
                batch_sizes=run_cfg.batch_sizes,
                prompt_len=run_cfg.prompt_len,
                engine_args=engine_args,
                output_path=output_results_path,
                planner_mode=profile_cfg.planner_mode,
                run_count=profile_cfg.run_count,
                run_count_factor_mode=profile_cfg.run_count_factor_mode,
                collect_outputs=False,
                complexity_limit=profile_cfg.complexity_limit,
                dryrun=dryrun,
            )
        except Exception as e:
            logger.error(f"Benchmark failed: {e}", exc_info=True)
            raise

    if not asyncio.run(run_benchmark()):
        return

    try:
        analyze_benchmark(cfg.output_dir)
    except Exception as e:
        click.echo(f"Analysis failed: {e}", err=True)


@cli.command()
@click.option(
    "--config",
    type=click.Path(exists=True),
    default="config.yaml",
    help="Path to config file",
)
@click.option(
    "--output", type=click.Path(), default="schema.json", help="Output file path"
)
def export_schema(config: str, output: str) -> None:
    """Export config schema as JSON."""
    cfg = BenchmarkConfig.load_from_yaml(config)
    schema = cfg.export_schema()

    with open(output, "w") as f:
        json.dump(schema, f, indent=2)

    click.echo(f"Schema exported to {output}")


if __name__ == "__main__":
    cli()
