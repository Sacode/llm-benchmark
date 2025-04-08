"""
Results Reporter for LLM Benchmark.

This module provides functionality to generate reports from benchmark results.
"""

import json
import logging
import os

import matplotlib.pyplot as plt
import numpy as np

from .types import AnalysisResults, BenchmarkResults, FullReport

logger = logging.getLogger(__name__)


class ResultsReporter:
    """Reporter for LLM benchmark results."""

    def __init__(self, output_dir: str = "results") -> None:
        """Initialize results reporter with output directory."""
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def update_output_dir(self, new_dir: str) -> None:
        """Update the output directory path."""
        self.output_dir = new_dir
        os.makedirs(new_dir, exist_ok=True)

    def save_json_report(self, results: FullReport, filename: str) -> str:
        """Save benchmark results as JSON file."""
        filepath = os.path.join(self.output_dir, filename)

        def _convert(obj: object) -> object:
            """Recursively convert Pydantic models to dicts."""
            if isinstance(obj, dict):
                return {k: _convert(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_convert(item) for item in obj]
            if hasattr(obj, "model_dump"):
                return obj.model_dump()
            return obj

        serializable_results = _convert(results)

        with open(filepath, "w") as f:
            json.dump(serializable_results, f, indent=2)

        logger.info(f"JSON report saved to: {filepath}")
        return filepath

    def _configure_plot(
        self,
        model_sizes: list[float],
        performance_metrics: list[float],
        model_names: list[str],
        metric_name: str,
        trend_params: tuple[float, float, float] | None,
    ) -> None:
        """Configure plot with data points, labels and optional trend line."""
        plt.figure(figsize=(10, 6))
        plt.scatter(model_sizes, performance_metrics, s=100, alpha=0.7)

        for i, name in enumerate(model_names):
            plt.annotate(
                name,
                (model_sizes[i], performance_metrics[i]),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
            )

        if trend_params:
            a, b, r_squared = trend_params
            x_range = np.linspace(min(model_sizes) * 0.8, max(model_sizes) * 1.2, 100)
            y_range = a * np.power(x_range, b)
            plt.plot(
                x_range,
                y_range,
                "r-",
                linewidth=2,
                label=f"Power Trend: y = {a:.4f} * x^{b:.4f}, R² = {r_squared:.4f}",
            )
            plt.legend()

        plt.xlabel("Model Size (Billions of Parameters)")
        plt.ylabel(metric_name)
        plt.title(f"LLM Performance Scaling: {metric_name} vs Model Size")
        plt.xscale("log")
        plt.yscale("log")
        plt.grid(True, which="both", ls="--", alpha=0.3)

    def generate_performance_plot(
        self,
        model_sizes: list[float],
        performance_metrics: list[float],
        model_names: list[str],
        metric_name: str,
        trend_params: tuple[float, float, float] | None = None,
        filename: str = "performance_plot.png",
    ) -> str:
        """Generate performance plot with optional trend line."""
        self._configure_plot(
            model_sizes, performance_metrics, model_names, metric_name, trend_params
        )

        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()
        logger.info(f"Performance plot saved to: {filepath}")
        return filepath

    def generate_comparison_table(
        self,
        benchmark_results: BenchmarkResults,
        metric_keys: list[str] | None = None,
    ) -> str:
        """Generate markdown table comparing benchmark results."""
        if metric_keys is None:
            metric_keys = ["prompt_tokens_per_second", "response_tokens_per_second"]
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
        for model_result in benchmark_results.model_dump().get("benchmark_results", []):
            model_name = getattr(model_result, "model_name", "Unknown")
            table += f"| {model_name} | "

            avg_metrics = getattr(model_result, "average_metrics", {})

            for key in metric_keys:
                # Look for the key in average_metrics
                value = avg_metrics.get(f"avg_{key}", "N/A")
                if isinstance(value, int | float):
                    table += f"{value:.2f} | "
                else:
                    table += f"{value} | "

            table += "\n"

        return table

    def _generate_markdown_sections(
        self,
        benchmark_results: BenchmarkResults,
        analysis_results: AnalysisResults | None,
        comparison_table: str,
        report_files: dict[str, str],
    ) -> str:
        """Generate markdown content sections for the full report."""
        content = "# LLM Benchmark Report\n\n"

        # Models Tested section
        content += "## Models Tested\n\n"
        content += (
            "\n".join(f"- {model}" for model in benchmark_results.models) + "\n\n"
        )

        # Performance Comparison section
        content += "## Performance Comparison\n\n"
        content += comparison_table + "\n\n"

        # Scaling Analysis section if available
        if analysis_results:
            content += self._generate_scaling_analysis_section(
                analysis_results, report_files
            )

        # Benchmark Details section
        content += self._generate_benchmark_details_section(benchmark_results)

        return content

    def _generate_scaling_analysis_section(
        self,
        analysis_results: AnalysisResults,
        report_files: dict[str, str],
    ) -> str:
        """Generate scaling analysis section of markdown report."""
        section = (
            "## Scaling Analysis\n\n"
            "### Power Law Scaling: y = a * x^b\n\n"
            f"- Coefficient (a): {analysis_results.coefficient_a:.4f}\n"
            f"- Exponent (b): {analysis_results.exponent_b:.4f}\n"
            f"- R² Correlation: {analysis_results.r_squared:.4f}\n"
            f"- Formula: {analysis_results.formula}\n\n"
        )

        if "plot" in report_files:
            plot_filename = os.path.basename(report_files["plot"])
            section += f"![Performance Scaling Plot]({plot_filename})\n\n"

        return section

    def _generate_benchmark_details_section(
        self,
        benchmark_results: BenchmarkResults,
    ) -> str:
        """Generate benchmark details section of markdown report."""
        section = (
            "## Benchmark Details\n\n"
            f"- Number of prompts: {len(benchmark_results.prompts)}\n"
            f"- Runs per model: {benchmark_results.runs_per_model}\n"
            f"- Temperature: {benchmark_results.temperature}\n"
        )

        if benchmark_results.max_tokens:
            section += f"- Max tokens: {benchmark_results.max_tokens}\n"

        return section

    def generate_full_report(
        self,
        benchmark_results: BenchmarkResults,
        analysis_results: AnalysisResults | None,
        report_name: str = "benchmark_report",
    ) -> dict[str, str]:
        """Generate complete benchmark report with JSON, plot and markdown."""
        report_files = {}

        # Save JSON results
        json_path = self.save_json_report(
            FullReport(
                benchmark_results=benchmark_results,
                analysis_results=analysis_results,
            ),
            f"{report_name}.json",
        )
        report_files["json"] = json_path

        # Generate performance plot if analysis results are available
        if analysis_results and analysis_results.data_points:
            model_sizes = analysis_results.data_points.model_sizes or []
            performance_metrics = analysis_results.data_points.performance_metrics or []

            if (
                model_sizes
                and performance_metrics
                and len(model_sizes) == len(performance_metrics)
            ):

                trend_params = None
                if (
                    analysis_results.coefficient_a is not None
                    and analysis_results.exponent_b is not None
                    and analysis_results.r_squared is not None
                ):
                    trend_params = (
                        analysis_results.coefficient_a,
                        analysis_results.exponent_b,
                        analysis_results.r_squared,
                    )

                plot_path = self.generate_performance_plot(
                    model_sizes=model_sizes,
                    performance_metrics=performance_metrics,
                    model_names=benchmark_results.models,
                    metric_name=analysis_results.metric_name or "Performance",
                    trend_params=trend_params,
                    filename=f"{report_name}_plot.png",
                )
                report_files["plot"] = plot_path

        # Generate comparison table
        comparison_table = self.generate_comparison_table(benchmark_results)

        # Create markdown report
        markdown_content = self._generate_markdown_sections(
            benchmark_results,
            analysis_results,
            comparison_table,
            report_files,
        )

        # Save markdown report
        markdown_path = os.path.join(self.output_dir, f"{report_name}.md")
        with open(markdown_path, "w") as f:
            f.write(markdown_content)

        report_files["markdown"] = markdown_path
        logger.info(f"Markdown report saved to: {markdown_path}")

        return report_files
