"""Data Analyzer for LLM Benchmark.

This module provides functionality to analyze benchmark results.
"""

import logging
from typing import Dict, List, Tuple, Any, Optional

from src.analysis.power_trend import PowerTrendAnalyzer

logger = logging.getLogger(__name__)

class DataAnalyzer:
    """Analyzer for LLM benchmark data."""

    def __init__(self):
        """Initialize the DataAnalyzer."""
        self.power_trend_analyzer = PowerTrendAnalyzer()
        logger.debug("DataAnalyzer initialized")

    def analyze_scaling_efficiency(
        self, 
        model_sizes: List[float], 
        performance_metrics: List[float],
        metric_name: str = "tokens_per_second"
    ) -> Dict[str, Any]:
        """Analyze scaling efficiency of models.

        Args:
            model_sizes: List of model sizes (e.g., parameter counts in billions).
            performance_metrics: List of performance metrics (e.g., tokens/second).
            metric_name: Name of the performance metric.

        Returns:
            Dictionary containing analysis results.
        """
        return self.power_trend_analyzer.analyze_scaling(
            x_values=model_sizes,
            y_values=performance_metrics,
            x_label="model_size_billions",
            y_label=metric_name
        )

    def analyze_benchmark_results(
        self,
        benchmark_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Analyze benchmark results.

        Args:
            benchmark_results: Dictionary containing benchmark results.

        Returns:
            Dictionary containing analysis results.
        """
        # Extract model sizes and performance metrics
        models = benchmark_results.get('models', [])
        model_sizes = []
        prompt_tokens_per_second = []
        response_tokens_per_second = []
        
        for model_name, model_results in benchmark_results.get('model_results', {}).items():
            # Extract model size (assuming it's in the format 'model:size')
            model_size = self._extract_model_size(model_name)
            if model_size is None:
                logger.warning(f"Could not extract model size from {model_name}, skipping in analysis")
                continue
                
            model_sizes.append(model_size)
            prompt_tokens_per_second.append(model_results.get('avg_prompt_tokens_per_second', 0))
            response_tokens_per_second.append(model_results.get('avg_response_tokens_per_second', 0))
        
        # Analyze scaling efficiency if we have enough data points
        analysis_results = {}
        
        if len(model_sizes) >= 2:
            # Analyze prompt tokens per second
            prompt_analysis = self.analyze_scaling_efficiency(
                model_sizes=model_sizes,
                performance_metrics=prompt_tokens_per_second,
                metric_name="prompt_tokens_per_second"
            )
            analysis_results['prompt_analysis'] = prompt_analysis
            
            # Analyze response tokens per second
            response_analysis = self.analyze_scaling_efficiency(
                model_sizes=model_sizes,
                performance_metrics=response_tokens_per_second,
                metric_name="response_tokens_per_second"
            )
            analysis_results['response_analysis'] = response_analysis
        else:
            logger.warning("Not enough data points for scaling analysis (need at least 2 models)")
        
        return analysis_results

    def _extract_model_size(self, model_name: str) -> Optional[float]:
        """Extract model size from model name.

        Args:
            model_name: Name of the model (e.g., 'llama2:7b').

        Returns:
            Model size in billions of parameters, or None if not found.
        """
        try:
            # Try to extract size from format like 'llama2:7b'
            if ':' in model_name:
                size_part = model_name.split(':')[-1].lower()
                if size_part.endswith('b'):
                    return float(size_part[:-1])
            
            # Try to extract size from format like 'llama-7b'
            for separator in ['-', '_']:
                if separator in model_name:
                    parts = model_name.split(separator)
                    for part in parts:
                        if part.lower().endswith('b'):
                            return float(part[:-1])
            
            logger.warning(f"Could not extract model size from {model_name}")
            return None
        except (ValueError, IndexError) as e:
            logger.warning(f"Error extracting model size from {model_name}: {e}")
            return None