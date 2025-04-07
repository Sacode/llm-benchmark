#!/usr/bin/env python3
"""LLM Benchmark CLI.

This module provides a command-line interface for the LLM benchmarking application.
"""

import os
import sys
import logging
import click
from typing import List, Optional

from src.controller.benchmark_controller import BenchmarkController

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('llm_benchmark.log')
    ]
)

logger = logging.getLogger(__name__)

@click.group()
@click.option('--debug/--no-debug', default=False, help='Enable debug logging')
def cli(debug):
    """LLM Benchmark - Tool for benchmarking LLM models using Ollama."""
    if debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Debug logging enabled")

@cli.command()
@click.option('--config', '-c', type=click.Path(exists=True), default='config.yaml', help='Path to configuration file')
@click.option('--profile', '-p', help='Profile to use from configuration (default: the default_profile in config)')
@click.option('--list-profiles', is_flag=True, help='List available profiles and exit')
@click.option('--mock', is_flag=True, help='Use mock Ollama interface for testing')
def run(
    config: str,
    profile: Optional[str],
    list_profiles: bool,
    mock: bool,
):
    """Run benchmarks on LLM models using the specified profile."""
    try:
        # If list-profiles flag is set, show available profiles and exit
        if list_profiles:
            # Load configuration directly without initializing the controller
            from src.config import load_config
            config_obj = load_config(config)
            config_data = config_obj.dict()
            
            click.echo("\nAvailable profiles:")
            for profile_name, profile in config_data.get("profiles", {}).items():
                if profile_name == config_data.get("default_profile"):
                    click.echo(f"- {profile_name} (default)")
                else:
                    click.echo(f"- {profile_name}")
                
                # Show profile details
                profile_dict = profile.dict() if hasattr(profile, 'dict') else profile
                click.echo(f"  Models: {', '.join(profile_dict.get('models', []))}")
                click.echo(f"  Prompts: {len(profile_dict.get('prompts', []))} prompts")
                click.echo(f"  Runs per model: {profile_dict.get('runs_per_model', 3)}")
                click.echo(f"  Report name: {profile_dict.get('report_name', 'benchmark_report')}")
                click.echo("")
            
            # Show common settings
            common = config_data.get("common", {})
            common_dict = common.dict() if hasattr(common, 'dict') else common
            click.echo("Common settings:")
            click.echo(f"  Output directory: {common_dict.get('output_dir', 'results')}")
            click.echo(f"  Ollama path: {common_dict.get('ollama_path', 'ollama')}")
            return
        
        # Initialize controller with the selected profile for benchmark run
        controller = BenchmarkController(
            config_path=config,
            profile_name=profile,
            use_mock=mock,
        )
        
        # If a non-existent profile was specified, but we're using the default,
        # show a warning to the user
        if profile and profile != controller.profile_name:
            click.echo(f"Warning: Profile '{profile}' not found. Using default profile '{controller.profile_name}' instead.")
        
        # Display which profile is being used
        click.echo(f"Using profile: {controller.profile_name}")
        click.echo(f"Common settings:")
        click.echo(f"  Output directory: {controller.output_dir}")
        click.echo(f"  Ollama path: {controller.ollama_path}")
        click.echo("")
        
        results = controller.run_benchmark()
        
        # Print summary of results
        click.echo("\nBenchmark completed successfully!")
        click.echo(f"Models tested: {', '.join(results['benchmark_results']['models'])}")
        click.echo(f"Total benchmark duration: {results['benchmark_results']['total_duration']:.2f} seconds")
        
        # Print report locations
        click.echo("\nReports generated:")
        for report_type, report_paths in results['report_files'].items():
            if isinstance(report_paths, dict):
                for file_type, file_path in report_paths.items():
                    click.echo(f"- {report_type.capitalize()} {file_type} report: {file_path}")
            else:
                click.echo(f"- {report_type.capitalize()} report: {report_paths}")
        
        # Print scaling analysis if available
        if results.get('prompt_analysis'):
            a = results['prompt_analysis']['coefficient_a']
            b = results['prompt_analysis']['exponent_b']
            r2 = results['prompt_analysis']['r_squared']
            click.echo(f"\nPrompt processing scaling: y = {a:.4f} * x^{b:.4f}, R² = {r2:.4f}")
        
        if results.get('response_analysis'):
            a = results['response_analysis']['coefficient_a']
            b = results['response_analysis']['exponent_b']
            r2 = results['response_analysis']['r_squared']
            click.echo(f"Response generation scaling: y = {a:.4f} * x^{b:.4f}, R² = {r2:.4f}")
        
    except Exception as e:
        logger.error(f"Benchmark failed: {e}", exc_info=True)
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

@cli.command()
@click.option('--output', '-o', default='config.yaml', help='Output path for configuration file')
def init(output: str):
    """Initialize a new configuration file with default settings and multiple profiles."""
    try:
        controller = BenchmarkController()
        config = controller.generate_default_config(output)
        
        click.echo(f"Configuration generated at: {output}")
        click.echo("\nAvailable profiles:")
        for profile_name in config.get("profiles", {}):
            if profile_name == config.get("default_profile"):
                click.echo(f"- {profile_name} (default)")
            else:
                click.echo(f"- {profile_name}")
        
        click.echo("\nYou can edit this file to customize your benchmark settings.")
        click.echo("To run a benchmark with a specific profile:")
        click.echo(f"  python -m src.main run --profile <profile_name>")
        
    except Exception as e:
        logger.error(f"Initialization failed: {e}", exc_info=True)
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

@cli.command()
@click.option('--config', '-c', type=click.Path(exists=True), default='config.yaml', help='Path to configuration file')
def list_profiles(config: str):
    """List available benchmark profiles."""
    try:
        # Load configuration directly without initializing the controller
        from src.config import load_config
        config_obj = load_config(config)
        config_data = config_obj.dict()
        
        click.echo("\nAvailable profiles:")
        for profile_name, profile in config_data.get("profiles", {}).items():
            if profile_name == config_data.get("default_profile"):
                click.echo(f"- {profile_name} (default)")
            else:
                click.echo(f"- {profile_name}")
            
            # Show profile details
            profile_dict = profile.dict() if hasattr(profile, 'dict') else profile
            click.echo(f"  Models: {', '.join(profile_dict.get('models', []))}")
            click.echo(f"  Prompts: {len(profile_dict.get('prompts', []))} prompts")
            click.echo(f"  Runs per model: {profile_dict.get('runs_per_model', 3)}")
            click.echo(f"  Report name: {profile_dict.get('report_name', 'benchmark_report')}")
            click.echo("")
        
        # Show common settings
        common = config_data.get("common", {})
        common_dict = common.dict() if hasattr(common, 'dict') else common
        click.echo("Common settings:")
        click.echo(f"  Output directory: {common_dict.get('output_dir', 'results')}")
        click.echo(f"  Ollama path: {common_dict.get('ollama_path', 'ollama')}")
        
    except Exception as e:
        logger.error(f"Failed to list profiles: {e}", exc_info=True)
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

@cli.command()
@click.option('--config', '-c', type=click.Path(exists=True), default='config.yaml', help='Path to configuration file')
@click.option('--mock', is_flag=True, help='Use mock Ollama interface for testing')
def list_models(config: str, mock: bool):
    """List available models from Ollama."""
    try:
        controller = BenchmarkController(config_path=config, use_mock=mock)
        models = controller.model_manager.list_models()
        
        click.echo("\nAvailable models:")
        for model in models:
            name = model.get('name', 'Unknown')
            size = model.get('size', 'Unknown size')
            modified = model.get('modified', 'Unknown date')
            click.echo(f"- {name} ({size}, modified: {modified})")
        
    except Exception as e:
        logger.error(f"Failed to list models: {e}", exc_info=True)
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

def main():
    """Entry point for the application."""
    try:
        cli()
    except Exception as e:
        logger.error(f"Unhandled exception: {e}", exc_info=True)
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

if __name__ == "__main__":
    main()