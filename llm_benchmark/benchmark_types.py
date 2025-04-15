import datetime

from pydantic import BaseModel, Field


def todict(obj, classkey=None) -> object:
    if isinstance(obj, dict):
        data = {}
        for (k, v) in obj.items():
            data[k] = todict(v, classkey)
        return data
    elif hasattr(obj, "_ast"):
        return todict(obj._ast())
    elif hasattr(obj, "__iter__") and not isinstance(obj, str):
        return [todict(v, classkey) for v in obj]
    elif hasattr(obj, "__dict__"):
        data = dict([(key, todict(value, classkey))
                     for key, value in obj.__dict__.items()
                     if not callable(value) and not key.startswith('_')])
        if classkey is not None and hasattr(obj, "__class__"):
            data[classkey] = obj.__class__.__name__
        return data
    elif isinstance(obj, datetime.datetime):
        return obj.strftime("%Y-%m-%d %H:%M:%S%z")
    else:
        return obj


class ModelDefinition(BaseModel):
    """Model definition for the benchmark."""

    class Config:
        frozen = True

    name: str = Field(
        description="Name of the model",
    )

    size_b: float = Field(
        description="Number of parameters in billions",
    )

    bits_per_param: int = Field(
        default=4,
        description="Number of bits per parameter",
    )
