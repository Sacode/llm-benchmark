"""Segmented performance models for LLM benchmarking."""

import logging
from abc import abstractmethod
from typing import Generic, Self, TypeVar

import numpy as np
import optype.numpy as onp
from numpy.typing import NDArray
from pandera.typing import DataFrame
from pydantic import BaseModel
from scipy.optimize import differential_evolution, minimize
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_log_error,
)

from llm_benchmark.analyzer.models import (
    FeaturesDataSchema,
    TrainDataSchema,
)

from .base import BasePerformanceModel, TrainingResults

logger = logging.getLogger(__name__)


class BaseModelParams(BaseModel):
    """Base class for segmented model parameters."""

    def to_ndarray(self) -> onp.Array1D[np.float64]:
        """
        Convert the model parameters parameters to a list of floats.

        Returns
        -------
        onp.Array1D[np.float64]
            A list containing the model state parameters in the order:
            [c, a, b, alpha, b_max, penalty_factor, threshold].

        """
        dump = self.model_dump()
        values = list(dump.values())
        array = np.array(values, dtype=np.float64)

        return array  # type: ignore

    @classmethod
    def from_ndarray(cls, params: onp.Array1D[np.float64]) -> Self:
        """
        Create a SegmentedModelParams instance from a NumPy array.

        Parameters
        ----------
        params : onp.Array1D[np.float64]
            A one-dimensional NumPy array containing the model parameters.

        Returns
        -------
        SegmentedModelParams
            An instance of SegmentedModelParams initialized with the given parameters.

        """
        kwargs = dict(zip(cls.model_fields.keys(), params, strict=True))
        return cls(**kwargs)


ParamsT = TypeVar("ParamsT", bound=BaseModelParams)


class BaseSegmentedModel(Generic[ParamsT], BasePerformanceModel):
    """Base class for segmented models."""

    def __init__(
        self,
        params_type: type[ParamsT],
        model_slug: str,
        model_name: str,
        params: ParamsT | None = None,
    ) -> None:
        """Initialize with features and targets."""
        super().__init__(model_slug, model_name)
        self.params = params
        self.params_type = params_type

    @abstractmethod
    def _train(
        self, x: DataFrame[FeaturesDataSchema], y: onp.Array1D[np.float64]
    ) -> ParamsT:
        """Train the log-linear regression model."""
        pass

    def _get_extra(self) -> dict[str, object]:
        return {}

    def train(self, df: DataFrame[TrainDataSchema]) -> TrainingResults:
        """Train the log-linear regression model."""
        x = FeaturesDataSchema.validate(df)
        y = df["target"].to_numpy()

        self.params = self._train(x, y)

        y_pred = self.predict(x)

        return TrainingResults(
            r2=r2_score(y, y_pred),
            r2_log=r2_score(np.log1p(y), np.log1p(y_pred)),
            mae=mean_absolute_error(y, y_pred),
            mape=mean_absolute_percentage_error(y, y_pred),
            rmsle=root_mean_squared_log_error(y, y_pred),
            params=self.params.model_dump(),
            extra=self._get_extra(),
        )

    def loss(
        self,
        params: onp.Array1D[np.float64],
        x: DataFrame[FeaturesDataSchema],
        y: onp.Array1D[np.float64],
    ) -> float:
        """Calculate loss between true and predicted values."""
        self.params = self.params_type.from_ndarray(params)
        y_pred = self.predict(x)
        loss = mean_squared_error(
            y, y_pred
        )  # mean_squared_error, mean_squared_log_error, mean_absolute_percentage_error
        return float(loss)


class SegmentedModelParams(BaseModelParams):
    """
    Represents the parameters of the segmented model.

    Attributes
    ----------
    c : float
        base performance constant.
    a : float
        model size exponent (typically ~1).
    b : float
        Exponent for the output length.
    alpha : float
        batch efficiency exponent (typically <1).
    b_max : float
        batch size at which saturation occurs.
    penalty_factor : float
        Factor for penalizing overload.
    threshold : float
        P*N*B threshold where memory limitations start.

    """

    c: float
    a: float
    b: float
    alpha: float
    b_max: float
    penalty_factor: float
    threshold: float


class SegmentedModel(BaseSegmentedModel[SegmentedModelParams]):
    """
    Physically-based segmented model for LLM inference performance.

    Parameters
    ----------
        params: Model parameters [C, a, b, alpha, B_max, beta, threshold]

    """

    def __init__(self, params: SegmentedModelParams | None = None) -> None:
        """Initialize with features and targets."""
        super().__init__(
            SegmentedModelParams,
            "segmented",
            "Physically-based segmented",
            params,
        )

    def _train(
        self, x: DataFrame[FeaturesDataSchema], y: onp.Array1D[np.float64]
    ) -> SegmentedModelParams:
        # Initial parameter guesses
        mean_p = x["model_size_b"].mean()
        max_p = x["model_size_b"].max()
        max_b = x["batch_size"].max()
        mean_n = x["seq_length"].mean()
        max_n = x["seq_length"].max()
        mean_tps = y.mean()

        initial_params = SegmentedModelParams(
            c=mean_tps,
            a=1.0,
            b=0.1,
            alpha=0.5,
            b_max=max_b,
            penalty_factor=0.5,
            threshold=mean_p * mean_n * max_b,
        )

        # Parameter bounds
        bounds_exp = [
            (0.1, mean_tps * 10),  # C: positive, reasonable range
            (0.1, 2.0),  # a: positive, reasonable range
            (0.01, 1.0),  # b: small positive value
            (0.1, 1.0),  # alpha: between 0 and 1
            (1.0, max_b * 2),  # B_max: positive, reasonable range
            (0.0, 1.0),  # beta (penalty_factor): between 0 and 1
            (
                1.0,
                max_p * max_n * max_b * 2,
            ),  # threshold
        ]

        # Optimize model parameters
        result_exp = minimize(  # type: ignore
            self.loss,
            x0=initial_params.to_ndarray(),
            args=(x, y),
            bounds=bounds_exp,
            method="l-bfgs-b",
        )

        # Get optimized parameters
        params = SegmentedModelParams.from_ndarray(result_exp.x)

        return params

    def predict(self, df: DataFrame[FeaturesDataSchema]) -> onp.Array1D[np.float64]:
        """Predict performance for given input features."""
        if self.params is None:
            raise ValueError("Model parameters are not set. Train the model first.")

        param_count, batch_size, seq_length = (
            df["model_size_b"].to_numpy(),
            df["batch_size"].to_numpy(),
            df["seq_length"].to_numpy(),
        )

        # Computational component (inverse of P^a * N^b)
        p_a = param_count**self.params.a
        n_b = seq_length**self.params.b
        comp_factor = (p_a * n_b) ** (-1)

        # Batch parallelism with saturation
        batch_factor = np.minimum(
            batch_size**self.params.alpha, self.params.b_max**self.params.alpha
        )

        # Represents the relative amount by which the load exceeds the threshold
        overload_factor = (
            np.maximum(0, param_count * seq_length * batch_size - self.params.threshold)
            / self.params.threshold
        )

        # Memory/bandwidth limitation factor
        mem_factor = 1.0 - self.params.penalty_factor * overload_factor

        # Prevent negative or zero values
        mem_factor = np.maximum(0.01, mem_factor)

        # Combined model
        tps = self.params.c * comp_factor * batch_factor * mem_factor

        return tps  # type: ignore

    def get_formula(self) -> str:
        """Return the formula used by the segmented model as a string."""
        if self.params is None:
            raise ValueError("Model parameters are not set. Train the model first.")

        bmax_formula = f"{self.params.b_max:.4f}"
        formula = (
            f"TPS ≈ {self.params.c:.4f} * "
            f"(P^{self.params.a:.4f} * N^{self.params.b:.4f})^(-1) * "
            f"min(B^{self.params.alpha:.4f}, "
            f"({bmax_formula})^{self.params.alpha:.4f}) * "
            f"(1 - {self.params.penalty_factor:.4f}*max(0, P*N*B - "
            f"{self.params.threshold:.1f})/{self.params.threshold:.1f})"
        )

        return formula


class SegmentedExperimentalModelParams(BaseModelParams):
    """Parameters for the experimental segmented model."""

    c: float
    a: float
    b: float
    alpha: float
    k_bmax: float
    d: float
    e: float
    gamma: float
    penalty_factor: float
    threshold: float


class SegmentedExperimentalModel(BaseSegmentedModel[SegmentedExperimentalModelParams]):
    """Experimental segmented model where B_max depends on P and N."""

    def __init__(self, params: SegmentedExperimentalModelParams | None = None) -> None:
        """Initialize with features and targets."""
        super().__init__(
            SegmentedExperimentalModelParams,
            "segmented_experimental",
            "Physically-based Experimental",
            params,
        )

    def _train(
        self, x: DataFrame[FeaturesDataSchema], y: NDArray[np.float64]
    ) -> SegmentedExperimentalModelParams:
        min_p = x["model_size_b"].min()
        mean_p = x["model_size_b"].mean()
        max_p = x["model_size_b"].max()
        min_b = x["batch_size"].min()
        mean_b = x["batch_size"].mean()
        max_b = x["batch_size"].max()
        min_n = x["seq_length"].min()
        mean_n = x["seq_length"].mean()
        max_n = x["seq_length"].max()
        min_tps = y.min()
        mean_tps = y.mean()
        max_tps = y.max()

        # Initial guesses for d and e
        initial_d = 1
        initial_e = 1
        # Guess K_bmax based on max_B and mean P, N with initial d, e
        min_k_bmax = min_b * (min_p**initial_d) * (min_n**initial_e)
        mean_k_bmax = mean_b * (mean_p**initial_d) * (mean_n**initial_e)
        max_k_bmax = max_b * (max_p**initial_d) * (max_n**initial_e)

        initial_params_exp = SegmentedExperimentalModelParams(
            c=mean_tps,  # C
            a=0.5,  # a
            b=0.1,  # b
            alpha=1.0,  # alpha (Log scaling factor)
            k_bmax=min_k_bmax,  # K_bmax
            d=initial_d,  # d
            e=initial_e,  # e
            gamma=1.0,  # gamma
            penalty_factor=0.5,  # beta (penalty_factor)
            threshold=mean_p * mean_n * max_b,  # threshold
        )

        logger.info(
            "Initial guesses:\n%s",
            initial_params_exp.model_dump(),
        )

        # Parameter bounds - adjust bounds for gamma if needed
        bounds_exp = [
            (1, max_tps),  # C
            (0.00001, 1.0),  # a
            (0.00001, 1.0),  # b
            (0.01, 10000.0),  # alpha (Log scaling factor)
            (min_k_bmax, max_k_bmax * 10),  # K_bmax
            (0.01, 10.0),  # d
            (0.01, 10.0),  # e
            (
                0.01,
                1000,
            ),  # gamma (Positive, represents overhead cost, wider range might be needed)
            (0.0, 100),  # penalty_factor
            (
                0.0,
                max_p * max_n * max_b * 200,
            ),  # threshold
        ]

        logger.info(
            "Bounds:\n%s",
            bounds_exp,
        )

        # Optimize model parameters
        # result_exp = differential_evolution(
        #     func=self.loss,  # Функция потерь
        #     bounds=bounds_exp,  # Границы параметров
        #     args=(x, y),  # Дополнительные аргументы для loss
        #     # strategy='best1bin', # Стратегия мутации/кроссинговера
        #     # maxiter=1000,       # Максимальное число итераций
        #     popsize=150,  # Размер популяции (>= 5, обычно 5-10 * число_параметров)
        #     # tol=0.01,           # Толерантность для сходимости
        #     # mutation=(0.5, 1),  # Коэффициент мутации
        #     # recombination=0.7,  # Коэффициент рекомбинации
        #     # disp=True           # Выводить прогресс оптимизации
        # )
        result_exp = minimize(  # type: ignore
            self.loss,
            initial_params_exp.to_ndarray(),
            args=(x, y),
            bounds=bounds_exp,
            method="nelder-mead",  # l-bfgs-b powell tnc nelder-mead
        )

        params = SegmentedExperimentalModelParams.from_ndarray(result_exp.x)

        return params

    def calc_batch_scaling(self, model_size_b: int, seq_length: int) -> float:
        """Calculate the batch scaling factor for the model and sequence length."""
        if self.params is None:
            raise ValueError("Model parameters are not set. Train the model first.")

        b_max: float = self.params.k_bmax / (
            model_size_b**self.params.d * seq_length**self.params.e
        )
        # Ensure B_max is at least 1
        b_max = np.maximum(b_max, 1.0)

        return b_max

    def predict(self, df: DataFrame[FeaturesDataSchema]) -> onp.Array1D[np.float64]:
        """Predict performance for given input features."""
        if self.params is None:
            raise ValueError("Model parameters are not set. Train the model first.")

        param_count, batch_size, seq_length = (
            df["model_size_b"].to_numpy(),
            df["batch_size"].to_numpy(),
            df["seq_length"].to_numpy(),
        )

        # Computational component
        p_a = param_count**self.params.a
        n_b = seq_length**self.params.b
        # Add small epsilon to prevent division by zero if P or N are very small or exponents are large
        comp_factor = (p_a * n_b + 1e-9) ** (-1)

        # Calculate B_max dependent on P and N using the dedicated method
        b_max = self.params.k_bmax / (
            param_count**self.params.d * seq_length**self.params.e
        )
        # print(f"b_max: {b_max}")
        # Ensure B_max is at least 1
        b_max = np.maximum(b_max, 1.0)

        # Batch parallelism with logarithmic growth and saturation dependent on P and N
        # Use log1p(x) which calculates log(1 + x) for better numerical stability near x=0
        log_batch = self.params.alpha * np.log1p(batch_size)
        log_b_max = self.params.alpha * np.log1p(b_max)
        # base_batch_factor = np.minimum(log_batch, log_b_max)
        base_batch_factor = log_b_max
        base_batch_factor = np.maximum(0.0, base_batch_factor)

        # Overhead factor: Use B / (gamma + B)
        # Add epsilon to prevent division by zero if gamma + batch_size is somehow zero
        overhead_modifier = batch_size / (self.params.gamma + batch_size + 1e-9)
        # Ensure modifier is between 0 and 1
        overhead_modifier = np.clip(overhead_modifier, 0.0, 1.0)

        # Apply overhead modifier to the batch factor
        batch_factor = base_batch_factor * overhead_modifier

        # Overload factor
        overload_factor = np.maximum(
            0, param_count * seq_length * batch_size - self.params.threshold
        ) / (
            self.params.threshold + 1e-9
        )  # Add epsilon to prevent division by zero

        # Memory/bandwidth limitation factor
        mem_factor = 1.0 - self.params.penalty_factor * overload_factor
        # Prevent negative or zero values for mem_factor
        mem_factor = np.maximum(0.01, mem_factor)

        # Combined model
        tps = self.params.c * comp_factor * batch_factor * mem_factor
        # Ensure TPS is non-negative
        tps = np.maximum(0.0, tps)

        return tps  # type: ignore

    def get_formula(self) -> str:
        """Return the formula used by the experimental segmented model as a string."""
        if self.params is None:
            raise ValueError("Model parameters are not set. Train the model first.")

        bmax_formula = (
            f"{self.params.k_bmax:.4f} / "
            f"(P^{self.params.d:.4f} * N^{self.params.e:.4f})"
        )
        log_term = f"{self.params.alpha:.4f} * log(1 + B)"
        log_bmax_term = f"{self.params.alpha:.4f} * log(1 + ({bmax_formula}))"
        # Updated overhead term in formula to use B / (gamma + B)
        overhead_term = f"(B / ({self.params.gamma:.4f} + B))"

        formula = (
            f"TPS ≈ {self.params.c:.4f} * "
            f"(P^{self.params.a:.4f} * N^{self.params.b:.4f})^(-1) * "
            f"min({log_term}, {log_bmax_term}) * "
            f"{overhead_term} * "
            f"(1 - {self.params.penalty_factor:.4f}*max(0, P*N*B - "
            f"{self.params.threshold:.1f})/{self.params.threshold:.1f})"
        )

        return formula
