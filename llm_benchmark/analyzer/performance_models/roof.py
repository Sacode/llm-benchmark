"""Segmented performance models for LLM benchmarking."""

import logging
from abc import abstractmethod
import math
from typing import Generic, Self, TypeVar

import numpy as np
import optype.numpy as onp
from numpy.typing import NDArray
from pandera.typing import DataFrame
from pydantic import BaseModel
from scipy.optimize import Bounds, differential_evolution, minimize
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


class BaseRoofModelParams(BaseModel):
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


ParamsT = TypeVar("ParamsT", bound=BaseRoofModelParams)


class BaseRoofModel(Generic[ParamsT], BasePerformanceModel):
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
        try:
            y_pred = self.predict(x)
        except Exception as e:
            logger.error("Error in predict:\n%s\n%s", self.params, e)
            raise
        loss = mean_squared_error(
            y, y_pred
        )  # mean_squared_error, mean_squared_log_error, mean_absolute_percentage_error
        return float(loss)


class RoofModelParams(BaseRoofModelParams):
    f_p: float
    f_t: float
    f_max: float
    m_p: float
    m_t: float
    m_max: float


class RoofModel(BaseRoofModel[RoofModelParams]):

    def __init__(self, params: RoofModelParams | None = None) -> None:
        """Initialize with features and targets."""
        super().__init__(
            RoofModelParams,
            "roof",
            "Roof",
            params,
        )

    def _train(
        self, x: DataFrame[FeaturesDataSchema], y: onp.Array1D[np.float64]
    ) -> RoofModelParams:
        # Initial parameter guesses
        mean_p = x["model_size_b"].mean()
        max_p = x["model_size_b"].max()
        max_b = x["batch_size"].max()
        mean_n = x["seq_length"].mean()
        max_n = x["seq_length"].max()
        mean_tps = y.mean()

        initial_params = RoofModelParams(
            f_p=0.00001,
            f_t=0.00001,
            f_max=1e12,
            m_p=0.00001,
            m_t=0.00001,
            m_max=1e11,
        )

        logger.info(
            "Initial guesses:\n%s",
            initial_params.model_dump(),
        )

        # Parameter bounds
        # bounds_exp = [
        #     (0.1, 20),  # f_p
        #     (0.1, 10240),  # f_t
        #     (0.1, 1000000000000),  # f_max
        #     (0.1, 4),  # m_p
        #     (0.1, 10240),  # m_t
        #     (0.01, 1000000000000),  # m_max
        #     (0.0, 1.0),  # penalty
        # ]

        bounds: Bounds = Bounds(
            lb=[
                1e-21,
                1e-21,
                1,
                1e-21,
                1e-21,
                0.01,
            ],
            ub=[
                1e9,
                1e9,
                1e21,
                1e9,
                1e9,
                1e21,
            ],
        )

        logger.info(
            "Bounds:\n%s",
            bounds,
        )

        # Optimize model parameters
        result_exp = differential_evolution(
            func=self.loss,  # Функция потерь
            bounds=bounds,  # Границы параметров
            args=(x, y),  # Дополнительные аргументы для loss
            # strategy='best1bin', # Стратегия мутации/кроссинговера
            # maxiter=1000,       # Максимальное число итераций
            popsize=150,  # Размер популяции (>= 5, обычно 5-10 * число_параметров)
            # tol=0.01,           # Толерантность для сходимости
            # mutation=(0.5, 1),  # Коэффициент мутации
            # recombination=0.7,  # Коэффициент рекомбинации
            # disp=True           # Выводить прогресс оптимизации
        )
        # result_exp = minimize(  # type: ignore
        #     self.loss,
        #     initial_params.to_ndarray(),
        #     args=(x, y),
        #     bounds=bounds,
        #     method="nelder-mead",  # l-bfgs-b powell tnc nelder-mead
        #     options={
        #         "maxiter": 10000,
        #         "disp": True,
        #     },
        # )

        # Get optimized parameters
        params = RoofModelParams.from_ndarray(result_exp.x)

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

        param_count = param_count * 1e9

        w = self.params.f_p * param_count + self.params.f_t * batch_size * seq_length**2
        tps_w = self.params.f_max * batch_size / w

        q = self.params.m_p * param_count + self.params.m_t * seq_length
        q_t = q / batch_size
        tps_q = self.params.m_max / q_t

        # tps = np.minimum(tps_w, tps_q)
        tps = self.params.f_max / w

        # (F M)/(M (a P + b T^2) + F (B d T + c P))
        # tps = (self.params.f_max * self.params.m_max) / (
        #     self.params.m_max
        #     * (self.params.f_p * param_count + self.params.f_t * seq_length**2)
        #     + self.params.f_max
        #     * (
        #         batch_size * self.params.m_t * seq_length
        #         + self.params.m_p * param_count
        #     )
        # )

        return tps  # type: ignore

    def calc_batch_scaling(self, model_size_b: int, seq_length: int) -> float:
        """Calculate the batch scaling factor for the model and sequence length."""
        if self.params is None:
            raise ValueError("Model parameters are not set. Train the model first.")

        b = (
            self.params.f_max
            * (self.params.m_p * model_size_b * 1e9 + self.params.m_t * seq_length)
            / self.params.m_max
            * (self.params.f_p * model_size_b * 1e9 + self.params.f_t * seq_length**2)
        )

        return b

    def get_formula(self) -> str:
        """Return the formula used by the segmented model as a string."""
        if self.params is None:
            raise ValueError("Model parameters are not set. Train the model first.")

        formula = (
            f"TPS ≈ min("
            f"{self.params.f_max:.2f} / ({self.params.f_p:.2f} * P + {self.params.f_t:.2f} * N^2), "
            f"{self.params.m_max:.2f} / ({self.params.m_p:.2f} * P + {self.params.m_t:.2f} * N))"
        )

        return formula


class PhysicalParams(BaseRoofModelParams):
    i: float
    p_c: float
    p_e: float
    k: float
    kv_c: float
    kv_b_c: float
    kv_p_e: float
    kv_s_e: float
    kv_b_e: float
    cap: float


class PhysicalModel(BaseRoofModel[PhysicalParams]):

    def __init__(self, params: PhysicalParams | None = None) -> None:
        """Initialize with features and targets."""
        super().__init__(
            PhysicalParams,
            "physical",
            "Physical",
            params,
        )

    def _train(
        self, x: DataFrame[FeaturesDataSchema], y: onp.Array1D[np.float64]
    ) -> PhysicalParams:
        # Initial parameter guesses
        mean_p = x["model_size_b"].mean()
        max_p = x["model_size_b"].max()
        mean_b = x["batch_size"].mean()
        max_b = x["batch_size"].max()
        mean_n = x["seq_length"].mean()
        max_n = x["seq_length"].max()
        mean_tps = y.mean()

        # i: float
        # p_c: float
        # p_e: float
        # kv_c: float
        # kv_p_e: float
        # kv_s_e: float
        # cap: float

        initial_i = 0.0
        initial_p_c = 1
        initial_p_e = 1.0
        initial_k = 10
        initial_kv_c = 2.0
        initial_kv_b_c = 1.0
        initial_kv_p_e = 0.25
        initial_kv_s_e = 1.0
        initial_kv_b_e = 1.0
        initial_cap = 1.0e9

        initial_params = PhysicalParams(
            i=initial_i,
            p_c=initial_p_c,
            p_e=initial_p_e,
            k=initial_k,
            kv_c=initial_kv_c,
            kv_b_c=initial_kv_b_c,
            kv_p_e=initial_kv_p_e,
            kv_s_e=initial_kv_s_e,
            kv_b_e=initial_kv_b_e,
            cap=initial_cap,
        )

        logger.info(
            "Initial guesses:\n%s",
            initial_params.model_dump(),
        )

        bounds: Bounds = Bounds(
            lb=[
                0,  # i
                1.0,  # p_c
                0.001,  # p_e
                4.0,  # k
                1.0,  # kv_c
                1.0,  # kv_b_c
                0.01,  # kv_p_e
                0.01,  # kv_s_e
                0.01,  # kv_b_e
                1000.0,  # cap
            ],
            ub=[
                0,  # i
                1.0e3,  # p_c
                2.0,  # p_e
                4.0,  # k
                1.0e3,  # kv_c
                1.0,  # kv_b_c
                2.0,  # kv_p_e
                3.0,  # kv_s_e
                2.0,  # kv_b_e
                1.0e15,  # cap
            ],
        )

        logger.info(
            "Bounds:\n%s",
            bounds,
        )

        # Optimize model parameters
        result_exp = differential_evolution(
            func=self.loss,  # Функция потерь
            bounds=bounds,  # Границы параметров
            args=(x, y),  # Дополнительные аргументы для loss
            # strategy='best1bin', # Стратегия мутации/кроссинговера
            # maxiter=1000,       # Максимальное число итераций
            popsize=150,  # Размер популяции (>= 5, обычно 5-10 * число_параметров)
            # tol=0.01,           # Толерантность для сходимости
            # mutation=(0.5, 1),  # Коэффициент мутации
            # recombination=0.7,  # Коэффициент рекомбинации
            # disp=True           # Выводить прогресс оптимизации
        )
        # result_exp = minimize(  # type: ignore
        #     self.loss,
        #     initial_params.to_ndarray(),
        #     args=(x, y),
        #     bounds=bounds,
        #     method="nelder-mead",  # l-bfgs-b powell tnc nelder-mead
        #     options={
        #         "maxiter": 10000,
        #         "disp": True,
        #     },
        # )

        # Get optimized parameters
        params = PhysicalParams.from_ndarray(result_exp.x)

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
        param_count = param_count * 1e9

        params_complexity = self.params.p_c * param_count**self.params.p_e * seq_length

        kv_complexity = (
            self.params.kv_c
            * param_count**self.params.kv_p_e
            * seq_length**self.params.kv_s_e
            * batch_size**self.params.kv_b_e
        )

        complexity = self.params.i + kv_complexity + params_complexity
        # complexity = self.params.i + self.params.a * params_factor * seq_length_factor
        # complexity = self.params.i + 0.00006 * params_factor * seq_length * (
        #     6 * param_count**self.params.p_e2 + seq_length
        # )

        # Логистическая функция
        # выравненная по центру в 0 и отмасштабированная до 1
        k = self.params.k  # 3, math.log(2 / (1 - 0.9))
        batch_efficiency = (
            2 / (1 + np.exp(-k * (self.params.cap * batch_size / complexity))) - 1
        )
        batch_efficiency = np.clip(batch_efficiency, 1e-6, 1.0)

        time = complexity / (self.params.cap * batch_efficiency)

        tps = batch_size * seq_length / time
        return tps  # type: ignore

    def calc_batch_scaling(self, model_size_b: int, seq_length: int) -> float:
        """Calculate the batch scaling factor for the model and sequence length."""
        if self.params is None:
            raise ValueError("Model parameters are not set. Train the model first.")

        # A = (p_c * param_count) ** kv_p_e * (kv_c * seq_length) ** kv_s_e
        # batch_size_opt ≈ (cap / A) ** (1 / kv_b_e)

        # Переводим в абсолютное количество параметров
        param_count = model_size_b * 1e9
        ln_term = math.log(2 / (1 - 0.9) - 1)  # ≈ 2.944

        # # Константа для логистической функции при efficiency = 0.9
        # # batch_efficiency = 0.9 => cap / complexity = ln(1 / 0.05263) / k ≈ 2.944 / k
        # complexity_target = self.params.cap * self.params.k / ln_term

        # # Постоянные части сложностей
        # params_complexity: float = (
        #     self.params.p_c * param_count
        # ) ** self.params.p_e * seq_length

        a: float = (self.params.p_c * param_count) ** self.params.kv_p_e * (
            self.params.kv_c * float(seq_length)
        ) ** self.params.kv_s_e

        # # Вычитаем фиксированные части из целевой сложности
        # kv_complexity_target = complexity_target - self.params.i - params_complexity
        kv_complexity_target = self.params.cap * self.params.k / ln_term
        if kv_complexity_target <= 0:
            raise ValueError(
                "kv_complexity_target <= 0: выбраны неподходящие параметры или cap слишком мал"
            )

        # Выражаем batch_size
        batch_size_opt: float = (kv_complexity_target / a) ** (1 / self.params.kv_b_e)

        return batch_size_opt

    def get_formula(self) -> str:
        """Return the formula used by the segmented model as a string."""
        if self.params is None:
            raise ValueError("Model parameters are not set. Train the model first.")

        formula = (
            f"TPS ≈ B * N / "
            f"({self.params.i:.2f} + "
            f"({self.params.kv_c:.2f} * N)^{self.params.kv_s_e:.2f} * "
            f"({self.params.p_c:.2f} * N)^{self.params.kv_p_e:.2f} * B^{self.params.kv_b_e:.2f} + "
            f"({self.params.p_c:.2f} * N)^{self.params.p_e:.2f} * N) / "
            f"{self.params.cap:.2f}"
            # f"({self.params.a:.2f} * (1 + exp(-{self.params.k:.2f} * "
            # f"(-{self.params.c:.2f} * {self.params.n:.2f} + B * N) / {self.params.n:.2f})) * "
            # f"{self.params.p_e1:.2f} * N * ({self.params.p_c:.2f} * N^{self.params.p_e2:.2f} + N)) / "
            # f"{self.params.f:.2f} * {self.params.n:.2f})"
        )

        return formula
