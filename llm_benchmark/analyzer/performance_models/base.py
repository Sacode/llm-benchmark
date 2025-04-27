from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import optype.numpy as onp
from pandera.typing import DataFrame
from pydantic import BaseModel

from llm_benchmark.analyzer.models import (
    FeaturesDataSchema,
    TrainDataSchema,
)


class TrainingResults(BaseModel):
    """Class to hold training results."""

    r2: float
    r2_log: float
    mae: float
    mape: float
    rmsle: float
    params: dict[str, object]
    extra: dict[str, Any]


class BasePerformanceModel(ABC):
    """Abstract base class for performance models."""

    def __init__(self, model_slug: str, model_name: str) -> None:
        self.model_slug = model_slug
        self.model_name = model_name

    @abstractmethod
    def train(self, df: DataFrame[TrainDataSchema]) -> TrainingResults:
        """Train the performance model with input features and target values."""
        pass

    @abstractmethod
    def predict(self, x: DataFrame[FeaturesDataSchema]) -> onp.Array1D[np.float64]:
        """Predict target values using the trained model."""
        pass

    @abstractmethod
    def visualize(self, df: DataFrame[TrainDataSchema], output_file: Path) -> None:
        """Visualize the model results using the provided dataframe."""
        pass

    def calc_batch_scaling(self, model_size_b: int, seq_length: int) -> float:
        return -1

    @abstractmethod
    def get_formula(self) -> str:
        pass
