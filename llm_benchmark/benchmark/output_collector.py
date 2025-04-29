"""Collects and manages outputs from asynchronous LLM requests."""

import asyncio
import logging
import time
from collections.abc import AsyncGenerator
from typing import Any

from vllm.v1.engine.async_llm import RequestOutput  # type: ignore[attr-defined]

from llm_benchmark.benchmark.models import (
    BatchMetrics,
    BenchmarkResult,
    BenchmarkSettings,
    OutputMetrics,
)

logger: logging.Logger = logging.getLogger(__name__)


class OutputCollector:
    """
    Collects and manages outputs from asynchronous LLM requests.

    Attributes:
        start_time: When collection began (nanoseconds)
        first_token_time: When first token was received (nanoseconds)
        end_time: When collection completed (nanoseconds)

    """

    def __init__(
        self,
        async_outputs: list[AsyncGenerator[RequestOutput, None]],
        collect_outputs: bool = False,
        name: str = "Unknown",
    ) -> None:
        """
        Initialize the OutputCollector.

        Args:
            async_outputs: List of async generators producing RequestOutput
            collect_outputs: Whether to collect all outputs (vs just timing)
            name: Identifier for this collector instance

        """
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
        """
        Wait for and return the first token output.

        Returns:
            Metrics for the first token output

        """
        logger.info(f"{self._name}: Waiting for first token...")
        await self._first
        result = self._first.result()
        if not isinstance(result, OutputMetrics):
            raise TypeError(f"Expected OutputMetrics, got {type(result)}")
        return result

    async def wait_done(self) -> BatchMetrics:
        """
        Wait for and return all collected outputs.

        Returns:
            List of output metrics for all collected tokens

        """
        logger.info(f"{self._name}: Waiting for all tokens...")
        output_metrics = await self._done
        batch_metrics = BatchMetrics(
            start_time=self.start_time,
            first_token_time=self.first_token_time,
            end_time=self.end_time,
            outputs=output_metrics,
        )
        return batch_metrics

    async def _collect_response(
        self, response: AsyncGenerator[RequestOutput, None]
    ) -> None:
        """
        Collect outputs from a single response stream.

        Args:
            response: Async generator producing RequestOutput objects

        """
        async for item in response:
            output_metrics = OutputMetrics(
                request_id=item.request_id,
                outputs_token_count=sum(
                    len(output.token_ids) for output in item.outputs
                ),
                time=time.monotonic_ns(),
            )
            if not self._first_done:
                self._first_done = True
                self.first_token_time = output_metrics.time
                self._first.set_result(output_metrics)
                logger.info(f"{self._name}: First token received.")
            if self._collect_outputs:
                self._outputs.append(output_metrics)

    async def _wait_collection_done(
        self, tasks: list[asyncio.Task[Any]]
    ) -> list[OutputMetrics]:
        """
        Wait for all collection tasks to complete.

        Args:
            tasks: List of async collection tasks

        Returns:
            List of collected output metrics

        """
        await asyncio.gather(*tasks)
        self.end_time = time.monotonic_ns()
        logger.info(f"{self._name}: All tokens received.")
        return self._outputs

    def _start_collect(self) -> asyncio.Task[list[OutputMetrics]]:
        """
        Start collecting outputs from all response streams.

        Returns:
            Task that will complete when all outputs are collected

        """
        tasks = [
            asyncio.create_task(self._collect_response(response))
            for response in self._async_outputs
        ]
        logger.info(f"{self._name}: Collection tasks started.")
        return asyncio.create_task(self._wait_collection_done(tasks))
