"""Utility functions for Ollama integration."""

import json
import logging
import subprocess
from collections.abc import Callable
from typing import TypeVar

import requests

from llm_benchmark.ollama.exceptions import OllamaError

logger = logging.getLogger(__name__)

T = TypeVar("T")


def handle_api_request(
    method: Callable[..., requests.Response],
    url: str,
    model_name: str | None = None,
    error_message: str = "API request failed",
    endpoint: str | None = None,
    **kwargs: object,
) -> requests.Response:
    """Handle API requests with error handling."""
    try:
        response = method(url, **kwargs)
        response.raise_for_status()
        return response
    except requests.RequestException as e:
        logger.error(f"{error_message}: {e}")
        raise OllamaError(
            error_message,
            model_name=model_name,
            endpoint=endpoint or url,
            reason=str(e),
        ) from e


def parse_json_response(
    response: requests.Response | str,
    error_message: str = "Failed to parse JSON response",
    model_name: str | None = None,
    endpoint: str | None = None,
) -> object:
    """Parse JSON response."""
    try:
        if isinstance(response, requests.Response):
            return response.json()
        else:
            return json.loads(response)
    except json.JSONDecodeError as e:
        logger.error(f"{error_message}: {e}")
        raise OllamaError(
            error_message, model_name=model_name, endpoint=endpoint, reason=str(e)
        ) from e


def execute_cli_command(
    cmd: list[str],
    model_name: str | None = None,
    error_message: str = "CLI command failed",
    capture_output: bool = True,
    check: bool = True,
    text: bool = True,
    input_text: str | None = None,
    timeout: float | None = None,
    env: dict[str, str] | None = None,
    capture_stderr: bool = True,
    endpoint: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute CLI command."""
    cmd_str = " ".join(cmd)
    logger.debug(f"Executing command: {cmd_str}")

    stderr_pipe = subprocess.PIPE if capture_stderr else subprocess.STDOUT

    try:
        if input_text is not None:
            # Use Popen for commands that require input
            # safe: cmd is list, no shell=True
            process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_pipe,
                text=text,
                env=env,
            )

            try:
                stdout, stderr = process.communicate(input=input_text, timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                stdout, stderr = process.communicate()
                logger.error(f"Command timed out after {timeout} seconds: {cmd_str}")
                raise subprocess.TimeoutExpired(
                    cmd=cmd,
                    timeout=timeout if timeout is not None else 0.0,
                    output=stdout,
                    stderr=stderr,
                ) from None

            if check and process.returncode != 0:
                logger.error(f"{error_message}: {stderr}")
                raise subprocess.SubprocessError(
                    f"Command failed with exit code {process.returncode}: {stderr}"
                )

            # Create a CompletedProcess-like object for consistency
            result: subprocess.CompletedProcess[str] = subprocess.CompletedProcess(
                args=cmd,
                returncode=process.returncode,
                stdout=stdout,
                stderr=stderr,
            )
            return result
        else:
            # Use run for commands that don't require input
            stderr_option = subprocess.PIPE if capture_stderr else None

            # safe: cmd is list, no shell=True
            return subprocess.run(
                cmd,
                capture_output=capture_output,
                text=text,
                check=check,
                timeout=timeout,
                env=env,
                stderr=stderr_option,
            )
    except subprocess.TimeoutExpired as e:
        logger.error(f"Command timed out after {timeout} seconds: {cmd_str}")
        raise OllamaError(
            f"{error_message}: Command timed out after {timeout} seconds",
            model_name=model_name,
            endpoint=endpoint or cmd_str,
            reason=f"Timeout after {timeout}s",
        ) from e
    except (subprocess.SubprocessError, FileNotFoundError) as e:
        logger.error(f"{error_message}: {e}")
        raise OllamaError(
            error_message,
            model_name=model_name,
            endpoint=endpoint or cmd_str,
            reason=str(e),
        ) from e


def parse_cli_json_output(
    result: subprocess.CompletedProcess[str],
    error_message: str = "Failed to parse CLI JSON output",
    model_name: str | None = None,
    multi_json: bool = False,
    endpoint: str | None = None,
) -> object:
    """Parse JSON output from CLI command."""
    try:
        if multi_json:
            return [
                json.loads(line) for line in result.stdout.strip().split("\n") if line
            ]
        else:
            return json.loads(result.stdout)
    except json.JSONDecodeError as e:
        logger.error(f"{error_message}: {e}")
        raise OllamaError(
            error_message,
            model_name=model_name,
            endpoint=endpoint,
            reason=f"JSON decode error: {e!s}. Output: {result.stdout[:100]}...",
        ) from e


def format_error(
    message: str,
    model_name: str | None = None,
    endpoint: str | None = None,
    reason: str | None = None,
) -> OllamaError:
    """Create a formatted OllamaError with consistent error details."""
    return OllamaError(
        message=message,
        model_name=model_name,
        endpoint=endpoint,
        reason=reason,
    )


def retry_operation(
    operation: Callable[[], T],
    max_attempts: int,
    retry_delay: float,
    operation_name: str,
    model_name: str | None = None,
) -> T:
    """
    Execute an operation with retry logic.

    Args:
    ----
        operation: The operation to execute
        max_attempts: Maximum number of attempts (including first)
        retry_delay: Delay between attempts in seconds
        operation_name: Name for logging
        model_name: Optional model name for error context

    Returns:
    -------
        The result of the operation if successful

    Raises:
    ------
        OllamaError: If all attempts fail
        Exception: Original exception if not OllamaError

    """
    attempts = 0
    last_exception: Exception | None = None

    while attempts < max_attempts:
        try:
            return operation()
        except OllamaError as e:
            last_exception = e
            attempts += 1
            if attempts >= max_attempts:
                logger.error(
                    f"Failed {operation_name} after {attempts} attempts"
                    + (f" for model {model_name}" if model_name else "")
                )
                raise

            logger.warning(
                f"Attempt {attempts}/{max_attempts - 1} failed for {operation_name}"
                + (f" (model: {model_name})" if model_name else "")
                + f". Retrying in {retry_delay} seconds..."
            )
            time.sleep(retry_delay)
        except Exception as e:
            last_exception = e
            attempts += 1
            if attempts >= max_attempts:
                logger.error(
                    f"Failed {operation_name} after {attempts} attempts"
                    + (f" for model {model_name}" if model_name else "")
                )
                raise OllamaError(
                    f"Failed {operation_name} after {attempts} attempts",
                    model_name=model_name,
                    reason=str(e),
                ) from e

            logger.warning(
                f"Attempt {attempts}/{max_attempts - 1} failed for {operation_name}"
                + (f" (model: {model_name})" if model_name else "")
                + f". Retrying in {retry_delay} seconds..."
            )
            time.sleep(retry_delay)

    raise OllamaError(
        f"Failed {operation_name} after {attempts} attempts",
        model_name=model_name,
        reason=str(last_exception) if last_exception else None,
    )


__all__ = [
    "execute_cli_command",
    "format_error",
    "handle_api_request",
    "parse_cli_json_output",
    "parse_json_response",
    "retry_operation",
]
