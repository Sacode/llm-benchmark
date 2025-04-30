"""Log-linear performance models for LLM benchmarking."""

from abc import abstractmethod

import numpy as np
import optype.numpy as onp
from numpy.typing import NDArray
from pandera.typing import DataFrame
from pydantic import BaseModel
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_log_error,
)

from llm_benchmark.analyzer.models import (
    FeaturesDataSchema,
    TrainDataSchema,
)
from llm_benchmark.analyzer.performance_models.base import (
    BasePerformanceModel,
    TrainingResults,
)


class LinearModelParams(BaseModel):
    """Parameters for a linear regression model."""

    intercept: float
    coefficients: dict[str, float]

    @classmethod
    def create_from_model(
        cls, model: LinearRegression, feature_names: list[str]
    ) -> "LinearModelParams":
        """Create state from a trained model."""
        return cls(
            intercept=float(model.intercept_),
            coefficients={
                name: float(coef)
                for name, coef in zip(feature_names, model.coef_, strict=True)
            },
        )

    def set_model_state(
        self, model: LinearRegression, feature_names: list[str]
    ) -> None:
        """Set the model state from a trained model."""
        self.intercept = float(model.intercept_)
        self.coefficients = {
            name: float(coef)
            for name, coef in zip(feature_names, model.coef_, strict=True)
        }


class BaseLinearModel(BasePerformanceModel):
    """Base class for log-linear regression models."""

    def __init__(
        self,
        model_slug: str,
        model_name: str,
        feature_names: list[str],
        params: LinearModelParams | None = None,
    ) -> None:
        """Initialize with features and targets."""
        super().__init__(model_slug, model_name)
        self.feature_names = feature_names
        self.params = params
        self.model = LinearRegression()
        if params:
            params.set_model_state(self.model, self.feature_names)

    @abstractmethod
    def get_x(self, df: DataFrame[FeaturesDataSchema]) -> NDArray[np.float64]:
        """Get the feature matrix from the dataframe."""
        pass

    def get_y(self, df: DataFrame[TrainDataSchema]) -> onp.Array1D[np.float64]:
        """Get the target variable from the dataframe."""
        return df["target"].to_numpy()

    @abstractmethod
    def _train(self, x: NDArray[np.float64], y: onp.Array1D[np.float64]) -> None:
        """Train the log-linear regression model."""
        pass

    @abstractmethod
    def _predict(self, x: NDArray[np.float64]) -> onp.Array1D[np.float64]:
        """Predict using the trained log-linear regression model."""
        pass

    def train(self, df: DataFrame[TrainDataSchema]) -> TrainingResults:
        """Train the log-linear regression model."""
        x = self.get_x(FeaturesDataSchema.validate(df))
        y = self.get_y(df)

        self._train(x, y)
        self.params = LinearModelParams.create_from_model(
            self.model, self.feature_names
        )

        y_pred = self._predict(x)

        return TrainingResults(
            r2=r2_score(y, y_pred),
            r2_log=r2_score(np.log1p(y), np.log1p(y_pred)),
            mae=mean_absolute_error(y, y_pred),
            mape=mean_absolute_percentage_error(y, y_pred),
            rmsle=root_mean_squared_log_error(y, y_pred),
            params=self.params.model_dump(),
            extra={
                "is_log": True,
            },
        )

    def predict(self, df: DataFrame[FeaturesDataSchema]) -> onp.Array1D[np.float64]:
        """Predict using the trained log-linear regression model."""
        x = self.get_x(df)
        y_pred = self._predict(x)
        return y_pred

    def get_formula(self) -> str:
        """Return the model formula as a string."""
        if self.params is None:
            raise ValueError("Model parameters are not set. Train the model first.")

        formula = f"TPS ≈ {np.expm1(self.params.intercept):.4f}"
        for feature_name, coef in self.params.coefficients.items():
            if coef >= 0:
                formula += f" * {feature_name}^{coef:.4f}"
            else:
                formula += f" / {feature_name}^{abs(coef):.4f}"

        return formula


class LogLinearModel(BaseLinearModel):
    """Log-linear regression model for performance prediction."""

    def __init__(
        self,
        params: LinearModelParams | None = None,
    ) -> None:
        """Initialize with features, targets, and feature names."""
        super().__init__(
            "log_linear",
            "Log-linear regression",
            feature_names=["P", "B", "N"],
            params=params,
        )

    def get_x(self, df: DataFrame[FeaturesDataSchema]) -> NDArray[np.float64]:
        """Get the feature matrix from the dataframe."""
        return df[["model_size_b", "batch_size", "seq_length"]].to_numpy()

    def _train(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> None:
        """Train the log-linear regression model."""
        x_log = np.log1p(x)
        y_log = np.log1p(y)

        self.model.fit(x_log, y_log)

    def _predict(self, x: NDArray[np.float64]) -> onp.Array1D[np.float64]:
        """Predict using the trained log-linear regression model."""
        x_log = np.log1p(x)
        y_log_pred = self.model.predict(x_log)
        y_pred = np.expm1(y_log_pred).astype(np.float64)
        y_pred[y_pred < 0] = 0
        return y_pred  # type: ignore


class SimplifiedLogLinearModel(BaseLinearModel):
    """Simplified log-linear model using selected features."""

    def __init__(
        self,
        params: LinearModelParams | None = None,
    ) -> None:
        """Initialize with features and targets."""
        super().__init__(
            "log_linear_simplified",
            "Simplified log-linear",
            feature_names=["P", "B"],
            params=params,
        )

    def get_x(self, df: DataFrame[FeaturesDataSchema]) -> NDArray[np.float64]:
        """Get the feature matrix from the dataframe."""
        return df[["model_size_b", "batch_size"]].to_numpy()

    def _train(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> None:
        """Train the simplified log-linear model."""
        x_log = np.log1p(x)
        y_log = np.log1p(y)

        self.model.fit(x_log, y_log)

    def _predict(self, x: NDArray[np.float64]) -> onp.Array1D[np.float64]:
        x_log = np.log1p(x)
        y_log_pred = self.model.predict(x_log)
        y_pred = np.expm1(y_log_pred).astype(np.float64)
        y_pred[y_pred < 0] = 0
        return y_pred  # type: ignore
