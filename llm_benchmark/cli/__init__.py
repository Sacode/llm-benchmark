"""CLI package for LLM Benchmark."""

from __future__ import annotations

import logging

import click

logger = logging.getLogger(__name__)


@click.group()
@click.option("--debug/--no-debug", default=False, help="Enable debug logging")
def cli(debug: bool) -> click.Group:
    """LLM Benchmark CLI for running benchmarks, listing profiles and models."""
    if debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Debug logging enabled")
    return cli


# Import commands to register with CLI group
from . import commands  # noqa: F401, E402
