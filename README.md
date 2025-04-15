# LLM Benchmark Framework

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/badge/package_manager-uv-blueviolet)](https://github.com/astral-sh/uv)

A comprehensive benchmarking framework for Large Language Models (LLMs) with performance metrics and scaling analysis.

**Author**: Dmitry Safonov  
**License**: MIT

## Table of Contents

- [LLM Benchmark Framework](#llm-benchmark-framework)
  - [Table of Contents](#table-of-contents)
  - [Features](#features)
  - [Quickstart](#quickstart)
    - [Using Docker (Recommended)](#using-docker-recommended)
  - [Installation](#installation)
    - [Prerequisites](#prerequisites)
    - [Setup](#setup)
  - [Usage](#usage)
    - [Key Commands](#key-commands)
  - [Configuration](#configuration)
  - [Benchmarking Methodology](#benchmarking-methodology)
  - [Project Structure](#project-structure)

## Features

- **Performance Metrics**: Measure tokens per second, latency, and scaling properties
- **Scaling Analysis**: Power trend formula (y = a × x^b) for performance analysis
- **Flexible Configuration**: YAML-based configuration with Pydantic validation
- **Multiple Backends**: Supports vLLM and other inference engines
- **Docker Support**: Easy containerized deployment

## Quickstart

### Using Docker (Recommended)

```bash
git clone https://github.com/your-repo/llm-benchmark.git
cd llm-benchmark
docker-compose -f docker/docker-compose.yml build
docker-compose -f docker/docker-compose.yml up
```

## Installation

### Prerequisites

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) package manager
- [Flit](https://flit.pypa.io/) for package building

### Setup

```bash
# Create virtual environment
uv venv

# Install with uv
uv pip install -e .

# Or install with flit
flit install --symlink
```

## Usage

### Key Commands

```bash
# List available benchmark profiles
python main.py list-profiles

# List available models
python main.py list-models

# Run benchmark with a profile
python main.py run --profile PROFILE_NAME
```

## Configuration

The framework uses a YAML configuration file (`config.yaml`) with the following structure:

```yaml
output_dir: "results"
default_vllm_engine_args:
  gpu_memory_utilization: 0.8
default_profile: "qwen_sampled"

model_families:
  - name: "Qwen"
    models:
      - name: "Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4"
        size_b: 0.494
        bits_per_param: 4

run_configs:
  - name: "default"
    context_lengths: [512, 1024, 2048, 4096, 8192, 16384]
    batch_sizes: [8, 32, 128, 512, 1024]
    prompt_len: 100

profiles:
  qwen_sampled:
    model_family: "Qwen"
    run_config: "default"
    benchmark_mode: "sampled"
    vllm_engine_args: {}
    complexity_limit: 9600000000
```

## Benchmarking Methodology

The framework implements a systematic approach to evaluate model performance:

1. **Performance Metrics**:
   - **Throughput (TPS)**: Tokens generated per second
   - **Latency per Token**: Time per token generation
   - **Scaling Analysis**: Power trend formula (y = a × x^b) to analyze performance scaling

2. **Test Configurations**:
   - **Minimal**: 2 model sizes, 1 context length, 3 batch sizes
   - **Recommended**: 3-4 model sizes, 3 context lengths, 4-5 batch sizes
   - **Selective**: Optimized combination of parameters for efficient testing

For full methodology details, see:

- [LLM Benchmark Principles](llm_benchmark/LLM-Benchmark-Principles.md)
- [Performance Model Methodology](llm_benchmark/analyzer/Performance-Model-Methodology.md)

## Project Structure

```
llm-benchmark/
├── llm_benchmark/          # Core package
│   ├── analyzer/           # Analysis and visualization
│   ├── benchmark/          # Benchmark execution logic
│   ├── benchmark_types.py  # Shared types
│   ├── cli.py              # Command line interface
│   ├── config.py           # Configuration models
│   ├── run_benchmark_async.py  # Async benchmark runner
│   └── LLM-Benchmark-Principles.md  # Methodology
├── config.yaml             # Example configuration
├── pyproject.toml          # Project configuration
└── README.md               # Documentation
