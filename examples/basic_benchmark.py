#!/usr/bin/env python3
"""
Basic LLM Benchmark Example

This script demonstrates how to run a basic benchmark using the LLM Benchmark application.
It shows how to programmatically use the BenchmarkController to run benchmarks and analyze results.
"""

import os
import sys
import logging
from pathlib import Path

# Add the parent directory to the Python path to import the application modules
sys.path.append(str(Path(__file__).parent.parent))

from src.controller.benchmark_controller import BenchmarkController

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)

logger = logging.getLogger(__name__)

def run_basic_benchmark():
    """Run a basic benchmark with minimal configuration."""
    
    # Create output directory
    output_dir = "example_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize the benchmark controller
    controller = BenchmarkController(output_dir=output_dir)
    
    # Define benchmark parameters
    models = ["llama2:7b"]  # Start with a smaller model for quick results
    prompts = ["Explain what a large language model is in simple terms."]
    runs_per_model = 1  # Use 1 run for a quick example, increase for more reliable results
    
    # Run the benchmark
    logger.info("Starting basic benchmark...")
    results = controller.run_benchmark(
        models=models,
        prompts=prompts,
        runs_per_model=runs_per_model,
        report_name="basic_benchmark",
    )
    
    # Print summary of results
    print("\nBenchmark completed successfully!")
    print(f"Models tested: {', '.join(results['benchmark_results']['models'])}")
    print(f"Total benchmark duration: {results['benchmark_results']['total_duration']:.2f} seconds")
    
    # Print report locations
    print("\nReports generated:")
    for report_type, report_paths in results['report_files'].items():
        for file_type, file_path in report_paths.items():
            print(f"- {report_type.capitalize()} {file_type} report: {file_path}")
    
    # Print performance metrics if available
    if results['benchmark_results'].get('benchmark_results'):
        model_results = results['benchmark_results']['benchmark_results'][0]
        avg_metrics = model_results.get('average_metrics', {})
        
        print("\nPerformance Metrics:")
        print(f"- Average Prompt Processing Speed: {avg_metrics.get('avg_prompt_tokens_per_second', 'N/A'):.2f} tokens/s")
        print(f"- Average Response Generation Speed: {avg_metrics.get('avg_response_tokens_per_second', 'N/A'):.2f} tokens/s")
        print(f"- Average Total Time: {avg_metrics.get('avg_total_time', 'N/A'):.2f} seconds")

def run_comparative_benchmark():
    """Run a benchmark comparing multiple models."""
    
    # Create output directory
    output_dir = "example_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize the benchmark controller
    controller = BenchmarkController(output_dir=output_dir)
    
    # Define benchmark parameters
    models = ["llama2:7b", "llama2:13b"]  # Compare different model sizes
    prompts = ["Explain the difference between supervised and unsupervised learning."]
    runs_per_model = 2  # Use 2 runs for more reliable results
    
    # Run the benchmark
    logger.info("Starting comparative benchmark...")
    results = controller.run_benchmark(
        models=models,
        prompts=prompts,
        runs_per_model=runs_per_model,
        report_name="comparative_benchmark",
    )
    
    # Print summary of results
    print("\nComparative Benchmark completed successfully!")
    print(f"Models tested: {', '.join(results['benchmark_results']['models'])}")
    print(f"Total benchmark duration: {results['benchmark_results']['total_duration']:.2f} seconds")
    
    # Print scaling analysis if available
    if results.get('prompt_analysis'):
        a = results['prompt_analysis']['coefficient_a']
        b = results['prompt_analysis']['exponent_b']
        r2 = results['prompt_analysis']['r_squared']
        print(f"\nPrompt processing scaling: y = {a:.4f} * x^{b:.4f}, R² = {r2:.4f}")
    
    if results.get('response_analysis'):
        a = results['response_analysis']['coefficient_a']
        b = results['response_analysis']['exponent_b']
        r2 = results['response_analysis']['r_squared']
        print(f"Response generation scaling: y = {a:.4f} * x^{b:.4f}, R² = {r2:.4f}")

if __name__ == "__main__":
    # Check if Ollama is installed
    import subprocess
    try:
        subprocess.run(["ollama", "--version"], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Error: Ollama is not installed or not in PATH.")
        print("Please install Ollama from https://ollama.com before running this example.")
        sys.exit(1)
    
    # Run the basic benchmark
    print("=== Running Basic Benchmark ===")
    run_basic_benchmark()
    
    # Ask user if they want to run the comparative benchmark
    response = input("\nDo you want to run a comparative benchmark with multiple models? (y/n): ")
    if response.lower() in ['y', 'yes']:
        print("\n=== Running Comparative Benchmark ===")
        run_comparative_benchmark()
    
    print("\nExample completed. Check the 'example_results' directory for detailed reports.")