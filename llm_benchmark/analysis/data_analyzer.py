import logging

from typing_extensions import Self

from llm_benchmark.analysis.power_trend import PowerTrendAnalyzer
from llm_benchmark.reporting.types import AnalysisResults

logger = logging.getLogger(__name__)


class DataAnalyzer:
    def __init__(self: Self) -> None:
        self.power_trend_analyzer = PowerTrendAnalyzer()
        logger.debug("DataAnalyzer initialized")

    def analyze_scaling_efficiency(
        self,
        model_sizes: list[float],
        performance_metrics: list[float],
        metric_name: str = "tokens_per_second",
    ) -> AnalysisResults:
        return self.power_trend_analyzer.analyze_scaling(
            x_values=model_sizes,
            y_values=performance_metrics,
            x_label="model_size_billions",
            y_label=metric_name,
        )

    def analyze_benchmark_results(
        self: Self, benchmark_results: dict[str, object]
    ) -> dict[str, AnalysisResults]:
        model_sizes = []
        prompt_tokens_per_second = []
        response_tokens_per_second = []

        for model_name, model_results in benchmark_results.get(
            "model_results", {}
        ).items():
            model_size = self._extract_model_size(model_name)
            if model_size is None:
                logger.warning(
                    f"Could not extract model size from {model_name}, skipping"
                )
                continue

            model_sizes.append(model_size)
            prompt_tokens_per_second.append(
                model_results.get("avg_prompt_tokens_per_second", 0)
            )
            response_tokens_per_second.append(
                model_results.get("avg_response_tokens_per_second", 0)
            )

        if len(model_sizes) < 2:
            logger.warning(
                "Not enough data points for scaling analysis (need at least 2 models)"
            )
            return {}

        return {
            "prompt_analysis": self.analyze_scaling_efficiency(
                model_sizes, prompt_tokens_per_second, "prompt_tokens_per_second"
            ),
            "response_analysis": self.analyze_scaling_efficiency(
                model_sizes, response_tokens_per_second, "response_tokens_per_second"
            ),
        }

    def _extract_model_size(self: Self, model_name: str) -> float | None:
        try:
            if ":" in model_name:
                size_part = model_name.split(":")[-1].lower()
                if size_part.endswith("b"):
                    return float(size_part[:-1])

            for separator in ["-", "_"]:
                if separator in model_name:
                    parts = model_name.split(separator)
                    for part in parts:
                        if part.lower().endswith("b"):
                            return float(part[:-1])

            logger.warning(f"Could not extract model size from {model_name}")
            return None
        except (ValueError, IndexError) as e:
            logger.warning(f"Error extracting model size from {model_name}: {e}")
            return None
