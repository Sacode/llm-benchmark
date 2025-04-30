# Project LLM Benchmark

A comprehensive framework for benchmarking Large Language Models (LLMs) with a focus on performance metrics and scaling analysis.

## Project Overview

- **Purpose**: Evaluates LLM performance across different hardware configurations, providing quantitative metrics on inference speed, scaling properties, and resource utilization
- **Primary Integration**: vLLM for model serving and inference
- **Key Metrics**: Prompt processing speed, response generation speed, scaling analysis with power trend formula (y = a × x^b)

## Technology Stack

- **Language**: Python 3.10+
- **Package Management**: UV
- **Build System**: Flit
- **Containerization**: Docker
- **Testing**: Python's unittest framework
- **Data Validation**: Pydantic V2 for data parsing and validation with type annotations, Pandera for pandas

## Project Structure

- **llm_benchmark/**: Core package
  - **analyzer/**: Analysis, plotting, scaling, visualization
  - **benchmark/**: Benchmark logic, planning, running, metrics
  - **cli.py**: CLI
  - **config.py**: Configuration models and logic

## Key Commands

- **Setup**: `uv pip install -e .`
- **Lint**: `ruff check .` and `mypy .`
- **Run Benchmark**: `python main.py run --profile <profile_name>`
- **List Models**: `python main.py list-models`
- **List Profiles**: `python main.py list-profiles`

## Conventions

- **Configuration**: YAML-based with profiles for different benchmark scenarios
- **Code Style**: Enforced by ruff and mypy with strict type checking
- **Documentation**: Minimal docstrings for public members only. Documentation should be concise and to the point
- **Data Structures**: All data structures must be implemented as Pydantic or Pandera classes rather than dictionaries, dataclasses, or other similar structures
- **Type Definitions**: Types must be defined in separate files (e.g., `models.py`) within each module
- **Code Simplicity**: Follow the KISS principle (Keep It Simple). Code should be straightforward and understandable. Avoid unnecessary design patterns and over-engineering
- **Pydantic Validation**: Always use the simplest validation approach with Pydantic V2, such as Field constraints instead of custom validators whenever possible
- **Type Safe**: Don't use Any, use specific types
- **Error handling**: Minimal
