"""Metrics Collector for LLM Benchmark.

This module provides functionality to measure performance metrics for LLM models.
"""

import time
import logging
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger(__name__)

class MetricsCollector:
    """Collector for LLM performance metrics."""

    def __init__(self):
        """Initialize the MetricsCollector."""
        self.metrics = {}  # Dictionary to store metrics by model name

    def collect_metrics(self, model_response: Dict[str, Any]) -> Dict[str, Any]:
        """Collect metrics from a model response.

        Args:
            model_response: The response from the model run.

        Returns:
            Dictionary containing the collected metrics.
        """
        metrics = {}
        
        # Extract metrics from Ollama response
        if "eval_count" in model_response:
            metrics["eval_count"] = model_response.get("eval_count")
        
        if "eval_duration" in model_response:
            metrics["eval_duration"] = model_response.get("eval_duration")
        
        if "prompt_eval_count" in model_response:
            metrics["prompt_eval_count"] = model_response.get("prompt_eval_count")
        
        if "prompt_eval_duration" in model_response:
            metrics["prompt_eval_duration"] = model_response.get("prompt_eval_duration")
        
        # Calculate tokens per second
        if "eval_count" in metrics and "eval_duration" in metrics and metrics["eval_duration"] > 0:
            metrics["response_tokens_per_second"] = metrics["eval_count"] / (metrics["eval_duration"] / 1e9)
        
        if "prompt_eval_count" in metrics and "prompt_eval_duration" in metrics and metrics["prompt_eval_duration"] > 0:
            metrics["prompt_tokens_per_second"] = metrics["prompt_eval_count"] / (metrics["prompt_eval_duration"] / 1e9)
        
        # Add model metadata
        model_name = model_response.get("model", "unknown")
        metrics["model_name"] = model_name
        metrics["total_duration"] = model_response.get("total_duration", 0)
        
        # Add wall clock time if available
        if "wall_clock_time" in model_response:
            metrics["wall_clock_time"] = model_response.get("wall_clock_time")
        
        # Store metrics by model name
        if model_name not in self.metrics:
            self.metrics[model_name] = []
        
        self.metrics[model_name].append(metrics)
        
        return metrics

    def process_metrics(self, model_name: str) -> Dict[str, Any]:
        """Process metrics for a specific model and return the results.

        Args:
            model_name: Name of the model to process metrics for.

        Returns:
            Dictionary containing processed metrics including averages.
        """
        if model_name not in self.metrics or not self.metrics[model_name]:
            logger.warning(f"No metrics available for model: {model_name}")
            return {}
        
        model_metrics = self.metrics[model_name]
        
        # Calculate averages
        avg_metrics = self.calculate_average_metrics(model_name)
        
        # Prepare the processed metrics
        processed_metrics = {
            "model_name": model_name,
            "run_count": len(model_metrics),
            "average_metrics": avg_metrics,
            "raw_metrics": model_metrics,
        }
        
        return processed_metrics

    def calculate_average_metrics(self, model_name: str) -> Dict[str, float]:
        """Calculate average metrics for a specific model.

        Args:
            model_name: Name of the model to calculate averages for.

        Returns:
            Dictionary containing the average metrics.
        """
        if model_name not in self.metrics or not self.metrics[model_name]:
            return {}
        
        model_metrics = self.metrics[model_name]
        
        # Initialize with keys we want to average
        keys_to_average = [
            "response_tokens_per_second",
            "prompt_tokens_per_second",
            "total_duration",
            "wall_clock_time",
        ]
        
        avg_metrics = {}
        for key in keys_to_average:
            values = [m.get(key, 0) for m in model_metrics if key in m]
            if values:
                avg_metrics[f"avg_{key}"] = sum(values) / len(values)
        
        return avg_metrics

    def get_performance_metrics(self, model_names: List[str]) -> Tuple[List[float], List[float]]:
        """Extract prompt and response performance metrics for a list of models.

        Args:
            model_names: List of model names to extract metrics for.

        Returns:
            Tuple containing lists of prompt and response performance metrics.
        """
        prompt_performance = []
        response_performance = []
        
        for model_name in model_names:
            avg_metrics = self.calculate_average_metrics(model_name)
            
            if "avg_prompt_tokens_per_second" in avg_metrics:
                prompt_performance.append(avg_metrics["avg_prompt_tokens_per_second"])
            else:
                prompt_performance.append(0)
                
            if "avg_response_tokens_per_second" in avg_metrics:
                response_performance.append(avg_metrics["avg_response_tokens_per_second"])
            else:
                response_performance.append(0)
        
        return prompt_performance, response_performance

    def get_all_metrics(self) -> Dict[str, List[Dict[str, Any]]]:
        """Get all collected metrics.

        Returns:
            Dictionary of all metrics organized by model name.
        """
        return self.metrics

    def clear_metrics(self, model_name: Optional[str] = None) -> None:
        """Clear collected metrics.

        Args:
            model_name: Optional model name to clear metrics for.
                        If None, clears all metrics.
        """
        if model_name:
            if model_name in self.metrics:
                self.metrics[model_name] = []
        else:
            self.metrics = {}