from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator
from vllm import AsyncEngineArgs
from vllm.v1.engine.async_llm import RequestOutput

from llm_benchmark.benchmark.collect_env import SystemEnv
from llm_benchmark.benchmark_types import ModelDefinition


class BenchmarkType(Enum):
    """Type of benchmark to run."""

    FULL = "full"
    MINIMAL = "minimal"
    SAMPLED = "sampled"


class BenchmarkSettings(BaseModel):
    model: ModelDefinition
    context_length: int
    batch_size: int
    prompt_len: int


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
    outputs: list[OutputMetrics]


class BenchmarkResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    benchmark_settings: BenchmarkSettings
    engine_args: object
    start_time: int
    end_time: int
    warmup: BatchMetrics | None = None
    benchmark: BatchMetrics | None = None
    cooldown: BatchMetrics | None = None
    success: bool = True
    exception: BaseException | None = None

    @field_validator("engine_args", mode="before")
    def convert_engine_args(cls, engine_args: AsyncEngineArgs) -> object:
        from llm_benchmark.benchmark_types import todict
        return todict(engine_args)


class BenchmarkSuiteResult(BaseModel):
    env_info: dict[str, Any]
    benchmark_results: list[BenchmarkResult]

    @field_validator("env_info", mode="before")
    def convert_system_env(cls, system_env: SystemEnv) -> dict[str, Any]:
        return system_env._asdict()