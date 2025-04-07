"""Results Reporter for LLM Benchmark.

This module provides functionality to generate reports from benchmark results.
"""

import logging
import json
import os
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Any, Optional, Tuple

logger = logging.getLogger(__name__)

class ResultsReporter:
    """Reporter for LLM benchmark results."""

    def __init__(self, output_dir: str = "results"):
        """Initialize the ResultsReporter.

        Args:
            output_dir: Directory to save reports.
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def save_json_report(self, results: Dict[str, Any], filename: str) -> str:
        """Save benchmark results as a JSON file.

        Args:
            results: Benchmark results dictionary.
            filename: Name of the output file.

        Returns:
            Path to the saved file.
        """
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"JSON report saved to: {filepath}")
        return filepath

    def generate_performance_plot(
        self,
        model_sizes: List[float],
        performance_metrics: List[float],
        model_names: List[str],
        metric_name: str,
        trend_params: Optional[Tuple[float, float, float]] = None,
        filename: str = "performance_plot.png",
    ) -> str:
        """Generate a performance plot.

        Args:
            model_sizes: List of model sizes in billions of parameters.
            performance_metrics: List of performance metrics.
            model_names: List of model names.
            metric_name: Name of the performance metric.
            trend_params: Optional tuple of (a, b, r_squared) for power trend.
            filename: Name of the output file.

        Returns:
            Path to the saved plot.
        """
        plt.figure(figsize=(10, 6))
        
        # Scatter plot of actual data points
        plt.scatter(model_sizes, performance_metrics, s=100, alpha=0.7)
        
        # Add labels to each point
        for i, name in enumerate(model_names):
            plt.annotate(name, (model_sizes[i], performance_metrics[i]), 
                        textcoords="offset points", xytext=(0,10), ha='center')
        
        # If trend parameters are provided, plot the trend line
        if trend_params:
            a, b, r_squared = trend_params
            x_range = np.linspace(min(model_sizes) * 0.8, max(model_sizes) * 1.2, 100)
            y_range = a * np.power(x_range, b)
            plt.plot(x_range, y_range, 'r-', linewidth=2, 
                    label=f'Power Trend: y = {a:.4f} * x^{b:.4f}, R² = {r_squared:.4f}')
            plt.legend()
        
        # Set labels and title
        plt.xlabel('Model Size (Billions of Parameters)')
        plt.ylabel(f'{metric_name}')
        plt.title(f'LLM Performance Scaling: {metric_name} vs Model Size')
        
        # Set log scales for better visualization
        plt.xscale('log')
        plt.yscale('log')
        
        # Add grid
        plt.grid(True, which="both", ls="--", alpha=0.3)
        
        # Save the plot
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Performance plot saved to: {filepath}")
        return filepath

    def generate_comparison_table(
        self,
        benchmark_results: Dict[str, Any],
        metric_keys: List[str] = ["prompt_tokens_per_second", "response_tokens_per_second"],
    ) -> str:
        """Generate a comparison table of benchmark results.

        Args:
            benchmark_results: Benchmark results dictionary.
            metric_keys: List of metric keys to include in the table.

        Returns:
            Formatted table as a string.
        """
        table = "# Model Performance Comparison\n\n"
        table += "| Model | "
        
        # Add metric columns
        for key in metric_keys:
            table += f"{key} | "
        
        table += "\n| --- | "
        for _ in metric_keys:
            table += "---: | "
        
        table += "\n"
        
        # Add rows for each model
        for model_result in benchmark_results.get("benchmark_results", []):
            model_name = model_result.get("model_name", "Unknown")
            table += f"| {model_name} | "
            
            avg_metrics = model_result.get("average_metrics", {})
            
            for key in metric_keys:
                # Look for the key in average_metrics
                value = avg_metrics.get(f"avg_{key}", "N/A")
                if isinstance(value, (int, float)):
                    table += f"{value:.2f} | "
                else:
                    table += f"{value} | "
            
            table += "\n"
        
        return table

    def generate_full_report(
        self,
        benchmark_results: Dict[str, Any],
        analysis_results: Dict[str, Any],
        report_name: str = "benchmark_report",
    ) -> Dict[str, str]:
        """Generate a full benchmark report.

        Args:
            benchmark_results: Benchmark results dictionary.
            analysis_results: Analysis results dictionary.
            report_name: Base name for report files.

        Returns:
            Dictionary with paths to generated report files.
        """
        report_files = {}
        
        # Save JSON results
        json_path = self.save_json_report(
            {
                "benchmark_results": benchmark_results,
                "analysis_results": analysis_results,
            },
            f"{report_name}.json"
        )
        report_files["json"] = json_path
        
        # Generate performance plot if analysis results are available
        if analysis_results:
            model_sizes = analysis_results.get("data_points", {}).get("model_sizes", [])
            performance_metrics = analysis_results.get("data_points", {}).get("performance_metrics", [])
            
            if model_sizes and performance_metrics and len(model_sizes) == len(performance_metrics):
                # Extract model names from benchmark results
                model_names = benchmark_results.get("models", [])
                
                # Extract trend parameters
                a = analysis_results.get("coefficient_a")
                b = analysis_results.get("exponent_b")
                r_squared = analysis_results.get("r_squared")
                
                if a is not None and b is not None and r_squared is not None:
                    trend_params = (a, b, r_squared)
                else:
                    trend_params = None
                
                # Generate plot
                plot_path = self.generate_performance_plot(
                    model_sizes=model_sizes,
                    performance_metrics=performance_metrics,
                    model_names=model_names,
                    metric_name=analysis_results.get("metric_name", "Performance"),
                    trend_params=trend_params,
                    filename=f"{report_name}_plot.png"
                )
                report_files["plot"] = plot_path
        
        # Generate comparison table
        comparison_table = self.generate_comparison_table(benchmark_results)
        
        # Create a markdown report
        markdown_content = f"# LLM Benchmark Report: {report_name}\n\n"
        
        # Add summary of models tested
        markdown_content += "## Models Tested\n\n"
        for model in benchmark_results.get("models", []):
            markdown_content += f"- {model}\n"
        
        markdown_content += "\n"
        
        # Add comparison table
        markdown_content += "## Performance Comparison\n\n"
        markdown_content += comparison_table
        markdown_content += "\n"
        
        # Add scaling analysis if available
        if analysis_results:
            markdown_content += "## Scaling Analysis\n\n"
            markdown_content += f"### Power Law Scaling: y = a * x^b\n\n"
            markdown_content += f"- Coefficient (a): {analysis_results.get('coefficient_a', 'N/A'):.4f}\n"
            markdown_content += f"- Exponent (b): {analysis_results.get('exponent_b', 'N/A'):.4f}\n"
            markdown_content += f"- R² Correlation: {analysis_results.get('r_squared', 'N/A'):.4f}\n"
            markdown_content += f"- Formula: {analysis_results.get('formula', 'N/A')}\n\n"
            
            if "plot" in report_files:
                plot_filename = os.path.basename(report_files["plot"])
                markdown_content += f"![Performance Scaling Plot]({plot_filename})\n\n"
        
        # Add benchmark details
        markdown_content += "## Benchmark Details\n\n"
        markdown_content += f"- Number of prompts: {len(benchmark_results.get('prompts', []))}\n"
        markdown_content += f"- Runs per model: {benchmark_results.get('runs_per_model', 'N/A')}\n"
        markdown_content += f"- Temperature: {benchmark_results.get('temperature', 'N/A')}\n"
        if benchmark_results.get('max_tokens'):
            markdown_content += f"- Max tokens: {benchmark_results.get('max_tokens')}\n"
        
        # Save markdown report
        markdown_path = os.path.join(self.output_dir, f"{report_name}.md")
        with open(markdown_path, 'w') as f:
            f.write(markdown_content)
        
        report_files["markdown"] = markdown_path
        logger.info(f"Markdown report saved to: {markdown_path}")
        
        return report_files