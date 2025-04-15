import asyncio
import logging
import time
from collections.abc import AsyncGenerator

from vllm.v1.engine.async_llm import RequestOutput

from llm_benchmark.benchmark.benchmark_types import OutputMetrics

logger: logging.Logger = logging.getLogger(__name__)


class OutputCollector:
    def __init__(
        self,
        async_outputs: list[AsyncGenerator[RequestOutput, None]],
        collect_outputs: bool = False,
        name: str = "Unknown"
    ):
        self.start_time: int = time.monotonic_ns()
        self.first_token_time: int | None = None
        self.end_time: int | None = None
        self._async_outputs = async_outputs
        self._collect_outputs = collect_outputs
        self._name = name
        self._outputs: list[OutputMetrics] = []
        self._first_done = False
        self._first = asyncio.get_running_loop().create_future()
        self._done = self._start_collect()

    async def wait_first(self) -> OutputMetrics:
        logger.info(f"{self._name}: Waiting for first token...")
        await self._first
        logger.info(f"{self._name}: First token received.")
        return self._first.result()

    async def wait_done(self) -> list[OutputMetrics]:
        logger.info(f"{self._name}: Waiting for all tokens...")
        metrics = await self._done
        logger.info(f"{self._name}: All tokens received.")
        return metrics

    async def _collect_response(self, response: AsyncGenerator[RequestOutput, None]):
        async for item in response:
            output_metrics = OutputMetrics.from_request_output(
                item, time.monotonic_ns())
            if not self._first_done:
                self._first_done = True
                self.first_token_time = time.monotonic_ns()
                self._first.set_result(output_metrics)
            if self._collect_outputs:
                self._outputs.append(output_metrics)

    async def _wait_collection_done(self, tasks: list[asyncio.Task]):
        await asyncio.gather(*tasks)
        self.end_time = time.monotonic_ns()
        logger.info(f"{self._name}: All collection tasks done.")
        return self._outputs

    def _start_collect(self):
        tasks = [asyncio.create_task(self._collect_response(response))
                 for response in self._async_outputs]
        logger.info(f"{self._name}: Collection tasks started.")
        return asyncio.create_task(self._wait_collection_done(tasks))