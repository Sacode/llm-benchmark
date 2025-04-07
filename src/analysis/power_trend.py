"""Power Trend Analysis for LLM Benchmark.

This module provides functionality to analyze performance scaling using power trend formula.
"""

import logging
import numpy as np
from scipy import optimize
from scipy import stats
from typing import Dict, List, Tuple, Any

logger = logging.getLogger(__name__)

class PowerTrendAnalyzer:
    """Analyzer for performance scaling using power trend formula (y = a * x^b)."""

    def __init__(self):
        """Initialize the PowerTrendAnalyzer."""
        pass

    def power_law_func(self, x: np.ndarray, a: float, b: float) -> np.ndarray:
        """Power law function: y = a * x^b.

        Args:
            x: Input values.
            a: Coefficient.
            b: Exponent.

        Returns:
            Output values.
        """
        return a * np.power(x, b)

    def fit_power_trend(
        self, 
        x_values: List[float], 
        y_values: List[float]
    ) -> Tuple[float, float, float, Dict[str, Any]]:
        """Fit a power trend to the data.

        Args:
            x_values: List of x values (e.g., model sizes in billions of parameters).
            y_values: List of y values (e.g., performance metrics like tokens/second).

        Returns:
            Tuple containing:
                - a: Coefficient in the power law formula.
                - b: Exponent in the power law formula.
                - r_squared: R² correlation coefficient.
                - additional_stats: Dictionary with additional statistics.
                
        Raises:
            ValueError: If there are not enough data points or if the lengths don't match.
            RuntimeError: If the curve fitting fails.
        """
        if len(x_values) < 2 or len(y_values) < 2:
            raise ValueError("Need at least two data points to fit a trend")
        
        if len(x_values) != len(y_values):
            raise ValueError("x_values and y_values must have the same length")
        
        # Convert to numpy arrays
        x = np.array(x_values)
        y = np.array(y_values)
        
        # Apply logarithmic transformation to linearize the power relationship
        # y = a * x^b becomes log(y) = log(a) + b * log(x)
        try:
            # Filter out non-positive values that can't be log-transformed
            valid_indices = (x > 0) & (y > 0)
            if np.sum(valid_indices) < 2:
                raise ValueError("Need at least two positive data points for log transformation")
            
            x_valid = x[valid_indices]
            y_valid = y[valid_indices]
            
            # Apply logarithmic transformation
            log_x = np.log(x_valid)
            log_y = np.log(y_valid)
            
            # Perform linear regression on transformed data
            slope, intercept, r_value, p_value, std_err = stats.linregress(log_x, log_y)
            
            # Extract parameters: log(y) = log(a) + b * log(x)
            # So b = slope and a = exp(intercept)
            b = slope
            a = np.exp(intercept)
            r_squared = r_value ** 2
            
            # Calculate predicted values using the power law
            y_pred = self.power_law_func(x_valid, a, b)
            
            # Calculate residuals and other statistics
            residuals = y_valid - y_pred
            rmse = np.sqrt(np.mean(residuals ** 2))
            
            # Calculate prediction intervals
            n = len(x_valid)
            p = 2  # Number of parameters (a and b)
            dof = max(0, n - p)
            
            # Standard error of the estimate
            se = np.sqrt(np.sum(residuals ** 2) / dof)
            
            # Create parameter covariance matrix (approximation)
            # In linear regression, we don't directly get pcov like in curve_fit
            pcov = np.array([[std_err**2, 0], [0, std_err**2]])
            
            additional_stats = {
                "rmse": rmse,
                "standard_error": se,
                "parameter_covariance": pcov.tolist(),
                "residuals": residuals.tolist(),
                "predicted_values": y_pred.tolist(),
                "data_points": {
                    "x": x_valid.tolist(),
                    "y": y_valid.tolist(),
                    "log_x": log_x.tolist(),
                    "log_y": log_y.tolist()
                },
                "transformation": {
                    "intercept": intercept,
                    "slope": slope,
                    "p_value": p_value,
                    "std_err": std_err
                }
            }
            
            logger.info(f"Power trend fit using log transformation: y = {a:.4f} * x^{b:.4f}, R² = {r_squared:.4f}")
            return a, b, r_squared, additional_stats
            
        except (ValueError, RuntimeError) as e:
            logger.error(f"Failed to fit power trend: {e}")
            raise RuntimeError(f"Failed to fit power trend: {e}")

    def predict(
        self, 
        x_value: float, 
        a: float, 
        b: float
    ) -> float:
        """Predict y value for a given x using the fitted power trend.

        Args:
            x_value: The x value to predict for.
            a: Coefficient in the power law formula.
            b: Exponent in the power law formula.

        Returns:
            Predicted y value.
        """
        return self.power_law_func(x_value, a, b)

    def generate_curve_points(
        self,
        a: float,
        b: float,
        x_min: float,
        x_max: float,
        num_points: int = 100
    ) -> Dict[str, List[float]]:
        """Generate points for plotting the power trend curve.

        Args:
            a: Coefficient in the power law formula.
            b: Exponent in the power law formula.
            x_min: Minimum x value.
            x_max: Maximum x value.
            num_points: Number of points to generate.

        Returns:
            Dictionary with 'x' and 'y' lists of values for the curve.
        """
        x_values = np.linspace(x_min, x_max, num_points).tolist()
        y_values = [self.predict(x, a, b) for x in x_values]
        
        return {
            "x": x_values,
            "y": y_values,
        }

    def analyze_scaling(
        self, 
        x_values: List[float], 
        y_values: List[float],
        x_label: str = "model_size",
        y_label: str = "performance"
    ) -> Dict[str, Any]:
        """Analyze scaling relationship between x and y values.

        Args:
            x_values: List of x values (e.g., model sizes).
            y_values: List of y values (e.g., performance metrics).
            x_label: Label for the x values.
            y_label: Label for the y values.

        Returns:
            Dictionary containing analysis results.
        """
        a, b, r_squared, additional_stats = self.fit_power_trend(x_values, y_values)
        
        # Generate curve points for plotting
        if len(x_values) >= 2:
            min_x = min(x_values)
            max_x = max(x_values)
            # Extend the curve a bit beyond the data range
            curve_points = self.generate_curve_points(
                a, b, 
                min_x * 0.8, 
                max_x * 1.2
            )
        else:
            curve_points = {"x": [], "y": []}
        
        # Prepare result dictionary
        result = {
            "coefficient_a": a,
            "exponent_b": b,
            "r_squared": r_squared,
            "formula": f"y = {a:.4f} * x^{b:.4f}",
            "x_label": x_label,
            "y_label": y_label,
            "curve_points": curve_points,
            **additional_stats,
        }
        
        return result