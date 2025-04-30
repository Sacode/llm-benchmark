"""Type definitions and utilities for LLM benchmark models and results."""

import datetime
from enum import Enum
import logging
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, Field

logger: logging.Logger = logging.getLogger(__name__)

T = TypeVar("T")


class DictConvertible(Protocol):
    """Protocol for objects that can be converted to dict."""

    def _ast(self) -> dict[str, Any]:
        """Convert object to dict using its _ast method."""
        ...


def todict(
    obj: DictConvertible | list[Any] | str | datetime.datetime | T,
    classkey: str | None = None,
) -> dict[str, Any] | list[Any] | str | T:
    """
    Recursively convert an object to a dictionary representation.

    Args:
        obj: The object to convert to dict
        classkey: Optional key to store the class name under

    Returns:
        Dictionary representation of the object

    """
    try:
        if isinstance(obj, dict):
            data = {}
            for k, v in obj.items():
                data[k] = todict(v, classkey)
            return data
        elif hasattr(obj, "_ast"):
            return todict(obj._ast())
        elif hasattr(obj, "__iter__") and not isinstance(obj, str):
            return [todict(v, classkey) for v in obj]
        elif hasattr(obj, "__dict__"):
            data = {
                key: todict(value, classkey)
                for key, value in obj.__dict__.items()
                if not callable(value) and not key.startswith("_")
            }
            if classkey is not None and hasattr(obj, "__class__"):
                data[classkey] = obj.__class__.__name__
            return data
        elif isinstance(obj, datetime.datetime):
            return obj.strftime("%Y-%m-%d %H:%M:%S%z")
        else:
            return obj
    except Exception as e:
        logger.warning(f"Error converting object to dict:\n{e}")
        return {"_error": f"Error converting object to dict:\n{e}"}


class PlannerMode(str, Enum):
    """Planner mode for the benchmark."""

    FULL = "full"
    MINIMAL = "minimal"
    SAMPLED = "sampled"


class RunCountFactorMode(str, Enum):
    """Run count factor mode for the benchmark."""

    EXACT = "exact"
    EQUAL_COMPLEXITY_LOG = "equal_complexity_log"


class ModelDefinition(BaseModel):
    """Model definition for the benchmark."""

    class Config:
        """Pydantic model configuration."""

        frozen = True

    name: str = Field(
        description="Name of the model",
    )

    size_b: float = Field(
        description="Number of parameters in billions",
    )

    bits_per_param: int = Field(
        default=16,
        description="Number of bits per parameter",
    )

    quantization_bits: int | None = Field(
        default=None,
        description="Number of bits used for quantization",
    )
