import logging

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from typing_extensions import Self

from llm_benchmark.reporting.types import AnalysisResults, DataPoints

logger = logging.getLogger(__name__)

import logging

logger = logging.getLogger(__name__)


class PowerTrendAnalyzer:
    def power_law_func(
        self: Self, x: NDArray[np.float64], a: float, b: float
    ) -> NDArray[np.float64]:
        return a * np.power(x, b)

    def fit_power_trend(
        self, x_values: list[float], y_values: list[float]
    ) -> tuple[float, float, float]:
        if len(x_values) < 2 or len(y_values) < 2:
            raise ValueError("Need at least two data points to fit a trend")

        if len(x_values) != len(y_values):
            raise ValueError("x_values and y_values must have the same length")

        x = np.array(x_values)
        y = np.array(y_values)

        try:
            valid = (x > 0) & (y > 0)
            if np.sum(valid) < 2:
                raise ValueError(
                    "Need at least two positive data points for log transformation"
                )

            x_valid = x[valid]
            y_valid = y[valid]

            log_x = np.log(x_valid)
            log_y = np.log(y_valid)

            slope, intercept, r_value, *_ = stats.linregress(log_x, log_y)

            b = slope
            a = np.exp(intercept)
            r_squared = r_value**2

            logger.info(
                f"Power trend fit: y = {a:.4f} * x^{b:.4f}, R² = {r_squared:.4f}"
            )
            return a, b, r_squared

        except (ValueError, RuntimeError) as e:
            logger.error(f"Failed to fit power trend: {e}")
            raise RuntimeError(f"Failed to fit power trend: {e}") from e

    def predict(self: Self, x_value: float, a: float, b: float) -> float:
        return float(self.power_law_func(np.array(x_value), a, b))

    def generate_curve_points(
        self, a: float, b: float, x_min: float, x_max: float, num_points: int = 100
    ) -> dict[str, list[float]]:
        x_values = np.linspace(x_min, x_max, num_points).tolist()
        y_values = [self.predict(x, a, b) for x in x_values]
        return {"x": x_values, "y": y_values}

    def analyze_scaling(
        self,
        x_values: list[float],
        y_values: list[float],
        x_label: str = "model_size",
        y_label: str = "performance",
    ) -> AnalysisResults:
        a, b, r_squared = self.fit_power_trend(x_values, y_values)

        return AnalysisResults(
            data_points=DataPoints(
                model_sizes=x_values,
                performance_metrics=y_values,
            ),
            coefficient_a=a,
            exponent_b=b,
            r_squared=r_squared,
            metric_name=y_label,
            formula=f"y = {a:.4f} * x^{b:.4f}",
        )
