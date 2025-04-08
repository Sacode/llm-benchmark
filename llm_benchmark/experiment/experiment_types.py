import datetime
from typing import Any, List, Optional
from pydantic import BaseModel, ConfigDict, field_validator

from vllm import AsyncEngineArgs
from vllm.v1.engine.async_llm import RequestOutput
from collect_env import SystemEnv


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


class BenchmarkSettings(BaseModel):
    prompt_len: int
    context_length: int
    batch_size: int
    collect_outputs: bool = False


class OutputMetrics(BaseModel):
    request_id: str
    outputs_token_count: int
    time: int

    @classmethod
    def from_request_output(cls, request_output: "RequestOutput", time: int) -> "OutputMetrics":
        return cls(
            request_id=request_output.request_id,
            outputs_token_count=sum(len(output.token_ids)
                                    for output in request_output.outputs),
            time=time,
        )


class BatchMetrics(BaseModel):
    start_time: int
    first_token_time: int
    end_time: int
    outputs: List[OutputMetrics]


class BenchmarkResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    benchmark_settings: BenchmarkSettings
    engine_args: object
    start_time: int
    end_time: int
    warmup: Optional[BatchMetrics]
    benchmark: Optional[BatchMetrics]
    cooldown: Optional[BatchMetrics]
    success: bool = True
    exception: Optional[BaseException] = None

    @field_validator("engine_args", mode="before")
    def convert_engine_args(cls, engine_args: AsyncEngineArgs) -> object:
        return todict(engine_args)


class BenchmarkSuiteResult(BaseModel):
    env_info: dict[str, Any]
    benchmark_results: List[BenchmarkResult]

    @field_validator("env_info", mode="before")
    def convert_system_env(cls, system_env: SystemEnv) -> dict[str, Any]:
        return system_env._asdict()
