"""Command line interface for LLM Benchmark."""
import asyncio
import json

import click

from llm_benchmark.analyzer.analyze_benchmark import main as analyze_benchmark
from llm_benchmark.benchmark.benchmark_runner import run_all
from llm_benchmark.config import BenchmarkConfig


@click.group()
def cli():
    """LLM Benchmark CLI."""
    pass

@cli.command()
@click.option("--config", type=click.Path(exists=True), default="config.yaml", 
              help="Path to config file")
def list_profiles(config: str):
    """List available benchmark profiles."""
    cfg = BenchmarkConfig.load_from_yaml(config)
    profiles = cfg.list_profiles()
    
    click.echo("Available profiles:")
    for name, desc in profiles.items():
        click.echo(f"  {name}: {desc}")

@cli.command()
@click.option("--config", type=click.Path(exists=True), default="config.yaml", 
              help="Path to config file")
def list_models(config: str):
    """List available models."""
    cfg = BenchmarkConfig.load_from_yaml(config)
    models = cfg.list_models()
    
    click.echo("Available models:")
    for model_id, desc in models.items():
        click.echo(f"  {model_id}: {desc}")

@cli.command()
@click.option("--config", type=click.Path(exists=True), default="config.yaml", 
              help="Path to config file")
@click.option("--profile", type=str, help="Profile name to run")
def run(config: str, profile: str | None):
    """Run benchmark for a profile."""
    cfg = BenchmarkConfig.load_from_yaml(config)
    profile_cfg = cfg.get_profile(profile)
    
    # Get models for the profile's family
    models = cfg.get_profile_models(profile)
    
    # Get run config
    run_cfg = cfg.get_run_config(profile_cfg.run_config)
    
    # Merge engine args with defaults
    engine_args = {
        **cfg.default_vllm_engine_args,
        **profile_cfg.vllm_engine_args
    }
    
    # Run the benchmark
    click.echo(f"Running benchmark for profile: {profile_cfg.model_family}")
    asyncio.run(
        run_all(
            models=models,
            context_lengths=run_cfg.context_lengths,
            batch_sizes=run_cfg.batch_sizes,
            prompt_len=run_cfg.prompt_len,
            engine_args=engine_args,
            output_path=cfg.output_dir,
            benchmark_type=profile_cfg.benchmark_mode,
            collect_outputs=False,
            complexity_limit=profile_cfg.complexity_limit,
        )
    )
    
    try:
        analyze_benchmark(cfg.output_dir)
    except Exception as e:
        click.echo(f"Analysis failed: {e}", err=True)

@cli.command()
@click.option("--config", type=click.Path(exists=True), default="config.yaml", 
              help="Path to config file")
@click.option("--output", type=click.Path(), default="schema.json",
              help="Output file path")
def export_schema(config: str, output: str):
    """Export config schema as JSON."""
    cfg = BenchmarkConfig.load_from_yaml(config)
    schema = cfg.export_schema()
    
    with open(output, "w") as f:
        json.dump(schema, f, indent=2)
    
    click.echo(f"Schema exported to {output}")

if __name__ == "__main__":
    cli()