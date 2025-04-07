"""Benchmark Runner for LLM Benchmark.

This module provides functionality to run benchmarks on different LLM models.
"""

import logging
import time
from typing import Dict, List, Any, Optional
from tqdm import tqdm

from src.models.model_manager import ModelManager
from src.metrics.metrics_collector import MetricsCollector

logger = logging.getLogger(__name__)

class BenchmarkRunner:
    """Runner for LLM benchmarks."""

    def __init__(
        self,
        model_manager: ModelManager,
        metrics_collector: MetricsCollector,
    ):
        """Initialize the BenchmarkRunner.

        Args:
            model_manager: ModelManager instance for interfacing with models.
            metrics_collector: MetricsCollector instance for collecting metrics.
        """
        self.model_manager = model_manager
        self.metrics_collector = metrics_collector

    def prepare_benchmark_prompts(
        self,
        prompt_template: str,
        variables: Optional[Dict[str, str]] = None,
        num_prompts: int = 1,
    ) -> List[str]:
        """Prepare prompts for benchmarking.

        Args:
            prompt_template: Template string for prompts.
            variables: Optional dictionary of variables to substitute in the template.
            num_prompts: Number of prompts to generate.

        Returns:
            List of prepared prompts.
        """
        prompts = []
        
        # Apply variables to template if provided
        if variables:
            for key, value in variables.items():
                prompt_template = prompt_template.replace(f"{{{key}}}", value)
        
        # Generate multiple prompts if needed
        for i in range(num_prompts):
            # Add a unique identifier to each prompt if generating multiple
            if num_prompts > 1:
                prompt = prompt_template.replace("{index}", str(i+1))
            else:
                prompt = prompt_template
            
            prompts.append(prompt)
        
        return prompts

    def run_single_benchmark(
        self,
        model_name: str,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run a benchmark on a single model with a single prompt.

        Args:
            model_name: Name of the model to benchmark.
            prompt: Prompt to send to the model.
            system_prompt: Optional system prompt to set context.
            temperature: Sampling temperature (0.0 to 1.0).
            max_tokens: Maximum number of tokens to generate.

        Returns:
            Dictionary containing benchmark results and metrics.
        """
        logger.info(f"Running benchmark on model: {model_name}")
        
        try:
            # Run the model (assumes model is already loaded)
            start_time = time.time()
            response = self.model_manager.run_model(
                model_name=model_name,
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            end_time = time.time()
            
            # Add additional timing information to response
            response["wall_clock_time"] = end_time - start_time
            
            # Submit raw metrics to MetricsCollector
            self.metrics_collector.collect_metrics(response)
            
            # Add benchmark metadata
            result = {
                "model_name": model_name,
                "prompt_length": len(prompt),
                "response_length": len(response.get("response", "")),
                "response": response.get("response", ""),
                "wall_clock_time": end_time - start_time,
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Benchmark failed for model {model_name}: {e}")
            raise RuntimeError(f"Benchmark failed for model {model_name}: {e}")

    def run_benchmark_suite(
        self,
        models: List[str],
        prompts: List[str],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        runs_per_model: int = 1,
    ) -> Dict[str, Any]:
        """Run a benchmark suite on multiple models with multiple prompts.

        Args:
            models: List of model names to benchmark.
            prompts: List of prompts to send to each model.
            system_prompt: Optional system prompt to set context.
            temperature: Sampling temperature (0.0 to 1.0).
            max_tokens: Maximum number of tokens to generate.
            runs_per_model: Number of runs per model for statistical significance.

        Returns:
            Dictionary containing benchmark results and metrics for all models.
        """
        results = {
            "models": models,
            "prompts": prompts,
            "system_prompt": system_prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "runs_per_model": runs_per_model,
            "benchmark_results": [],
        }
        
        total_runs = len(models) * len(prompts) * runs_per_model
        progress_bar = tqdm(total=total_runs, desc="Running benchmarks")
        
        for model_name in models:
            model_results = {
                "model_name": model_name,
                "runs": [],
            }
            
            # Run benchmarks for this model (model loading/unloading is handled by the controller)
            for prompt in prompts:
                for run in range(runs_per_model):
                    try:
                        run_result = self.run_single_benchmark(
                            model_name=model_name,
                            prompt=prompt,
                            system_prompt=system_prompt,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                        
                        run_result["run_id"] = run + 1
                        run_result["prompt_id"] = prompts.index(prompt) + 1
                        
                        model_results["runs"].append(run_result)
                        
                    except Exception as e:
                        logger.error(f"Run failed for model {model_name}, prompt {prompts.index(prompt) + 1}, run {run + 1}: {e}")
                        model_results["runs"].append({
                            "run_id": run + 1,
                            "prompt_id": prompts.index(prompt) + 1,
                            "error": str(e),
                        })
                    
                    progress_bar.update(1)
            
            results["benchmark_results"].append(model_results)
        
        progress_bar.close()
        return results