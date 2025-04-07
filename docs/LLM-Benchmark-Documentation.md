# LLM Benchmark Documentation

## Table of Contents
- [Introduction](#introduction)
- [Installation and Setup](#installation-and-setup)
- [Usage Guide](#usage-guide)
- [Benchmarking Methodology](#benchmarking-methodology)
- [Interpreting Results](#interpreting-results)
- [Troubleshooting](#troubleshooting)
- [Advanced Usage](#advanced-usage)
- [Contributing](#contributing)

## Introduction

### Purpose of the Application

LLM Benchmark is a specialized tool designed to evaluate the performance of Large Language Models (LLMs) across different hardware configurations. The primary purpose is to provide quantitative metrics that help users understand:

- How different LLM models perform on their specific hardware
- How performance scales with model size
- The trade-offs between model size and inference speed

This benchmarking tool is particularly valuable for researchers, developers, and organizations that need to make informed decisions about which LLM models to deploy based on their hardware constraints and performance requirements.

### Key Features

- **Model Performance Measurement**: Accurately measures prompt processing and response generation speeds in tokens per second
- **Scaling Analysis**: Applies a power trend formula (y = a × x^b) to analyze how performance scales with model size
- **Statistical Significance**: Runs multiple iterations for each model to ensure reliable results
- **Comprehensive Reporting**: Generates detailed reports with visualizations and statistical analysis
- **Docker Support**: Runs in a containerized environment for consistent benchmarking across different systems
- **Ollama Integration**: Seamlessly works with Ollama to benchmark a wide range of LLM models

### Target Audience

- **ML Engineers and Researchers**: Who need to evaluate LLM performance for research or production deployment
- **DevOps and Infrastructure Teams**: Who need to plan hardware requirements for LLM deployments
- **Software Developers**: Building applications that incorporate LLMs and need to understand performance characteristics
- **Hardware Manufacturers**: Interested in benchmarking their hardware for LLM workloads
- **Academic Institutions**: Conducting research on LLM efficiency and scaling properties
## Installation and Setup

### Prerequisites

Before installing LLM Benchmark, ensure you have the following prerequisites:

1. **Python 3.10 or higher**: The application requires Python 3.10+ due to its dependency requirements.

2. **Ollama**: The benchmark uses [Ollama](https://ollama.com) to run LLM models. Install Ollama by following the instructions on their website:
   - For macOS/Linux: `curl -fsSL https://ollama.com/install.sh | sh`
   - For Windows: Download the installer from the Ollama website

3. **Docker (Optional)**: For containerized execution, you'll need:
   - Docker Engine 19.03.0+
   - Docker Compose 1.27.0+

4. **Hardware Requirements**:
   - CPU: Modern multi-core processor (8+ cores recommended for larger models)
   - RAM: Minimum 16GB, 32GB+ recommended for models larger than 13B parameters
   - Storage: At least 10GB free space for model downloads
   - GPU (Optional): NVIDIA GPU with CUDA support will significantly improve performance

### Installation Steps

#### Local Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/llm-benchmark.git
   cd llm-benchmark
   ```

2. **Install the package**:
   ```bash
   pip install -e .
   ```
   This will install all required dependencies, including numpy, scipy, matplotlib, click, pyyaml, docker, requests, and tqdm.

3. **Verify installation**:
   ```bash
   python main.py --help
   ```
   You should see the help message for the LLM Benchmark CLI.

#### Docker Installation

1. **Navigate to the docker directory**:
   ```bash
   cd llm-benchmark/docker
   ```

2. **Build and run using Docker Compose**:
   ```bash
   docker-compose up --build
   ```
   This will build the Docker image and start the container with the LLM Benchmark application.

### Configuration Options

LLM Benchmark uses a YAML configuration file to specify benchmark parameters. You can generate a default configuration file using:

```bash
python main.py init --output config.yaml
```

The configuration file includes the following options:

```yaml
# Models to benchmark
models:
  - llama2:7b
  - llama2:13b
  - llama2:70b

# Prompts to use for benchmarking
prompts:
  - "Explain the concept of artificial intelligence in simple terms."
  - "What are the key differences between machine learning and deep learning?"
  - "Describe the potential impact of large language models on society."
## Usage Guide

### Basic Usage with Examples

LLM Benchmark provides a command-line interface (CLI) for running benchmarks. Here are some basic usage examples:

1. **Generate a default configuration file**:
   ```bash
   python main.py init --output config.yaml
   ```

2. **List available models from Ollama**:
   ```bash
   python main.py list-models
   ```

3. **Run benchmarks using a configuration file**:
   ```bash
   python main.py run --config config.yaml
   ```

4. **Run benchmarks with specific models and prompts**:
   ```bash
   python main.py run --model llama2:7b --model llama2:13b --prompt "Explain AI in simple terms."
   ```

### Command-line Options

The LLM Benchmark CLI provides several commands and options:

#### Global Options

```
--debug / --no-debug  Enable debug logging
--help                Show this message and exit.
```

#### Commands

1. **init**: Initialize a new configuration file with default settings.
   ```
   --output, -o TEXT  Output path for configuration file
   ```

2. **list-models**: List available models from Ollama.
   ```
   --ollama-mode TEXT  Ollama interface mode (cli or api)
   --ollama-path TEXT  Path to Ollama executable (for CLI mode)
   --ollama-url TEXT   URL to Ollama API service (for API mode)
   ```

3. **run**: Run benchmarks on LLM models.
   ```
   -c, --config PATH           Path to configuration file
   -o, --output-dir TEXT       Directory to save results
   --ollama-mode TEXT          Ollama interface mode (cli or api)
   --ollama-path TEXT          Path to Ollama executable (for CLI mode)
   --ollama-url TEXT           URL to Ollama API service (for API mode)
   -m, --model TEXT            Model(s) to benchmark
   -p, --prompt TEXT           Prompt(s) to use for benchmarking
   -s, --system-prompt TEXT    System prompt to set context
   -t, --temperature FLOAT     Sampling temperature
   --max-tokens INTEGER        Maximum tokens to generate
   --runs INTEGER              Number of runs per model
   --report-name TEXT          Base name for report files
   ```

### Running Different Benchmark Scenarios

#### Scenario 1: Quick Benchmark of a Single Model

```bash
python main.py run --model llama2:7b --prompt "Explain quantum computing." --runs 1
```

#### Scenario 2: Comparing Multiple Models with the Same Prompt

```bash
python main.py run --model llama2:7b --model llama2:13b --model llama2:70b --prompt "Summarize the history of artificial intelligence."
```

#### Scenario 3: Testing a Model with Multiple Prompts

```bash
python main.py run --model llama2:7b --prompt "Explain neural networks." --prompt "Describe reinforcement learning." --prompt "What is transfer learning?"
```

#### Scenario 4: Comprehensive Benchmark with Custom Parameters

```bash
python main.py run --config config.yaml --output-dir custom_results --temperature 0.5 --max-tokens 500 --runs 5 --report-name detailed_benchmark
```

#### Scenario 5: Docker-based Benchmark

```bash
cd docker
docker-compose run llm-benchmark run --model llama2:7b --model llama2:13b
```

# System prompt to set context
system_prompt: "You are a helpful AI assistant. Provide clear and concise responses."

# Sampling temperature (0.0 to 1.0)
temperature: 0.7

# Maximum tokens to generate
max_tokens: 1000

# Number of runs per model for statistical significance
runs_per_model: 3

# Directory to save results
output_dir: results

# Ollama configuration
ollama:
  # Mode can be "cli" or "api"
  mode: "api"
  # Path to Ollama executable (used in CLI mode)
  path: "ollama"
  # URL to Ollama API service (used in API mode)
  url: "http://localhost:11434/api"
```

You can customize these settings based on your specific benchmarking needs.

### Ollama Interface Modes

LLM Benchmark supports two modes for interacting with Ollama:

1. **API Mode (Recommended)**: Connects to the Ollama API service via HTTP
2. **CLI Mode (Deprecated)**: Uses the Ollama command-line interface

#### API Mode

The API mode is the recommended approach for interacting with Ollama. It offers several advantages:

- Allows the use of already deployed Ollama infrastructure
- Can connect to Ollama running on a different machine or in a container
- More consistent with modern application architecture

To use the API mode, configure the following in your `config.yaml`:

```yaml
common:
  ollama:
    mode: "api"
    url: "http://localhost:11434/api"
```

You can change the URL to point to a remote Ollama service if needed.

#### CLI Mode

The CLI mode is deprecated and will be removed in future versions. It requires the Ollama executable to be installed and accessible on the system where the benchmark is running.

To use the CLI mode (not recommended), configure the following in your `config.yaml`:

```yaml
common:
  ollama:
    mode: "cli"
    path: "ollama"
```

#### Switching Between Modes

To switch between modes, simply update the `mode` parameter in your configuration file:

```yaml
common:
  ollama:
    mode: "api"  # Change to "cli" if needed (not recommended)
```

Or specify the mode when running the benchmark:

```bash
python main.py run --config config.yaml --ollama-mode api
```

### Considerations for Using API Mode

When using the API mode, ensure that:

1. The Ollama service is running and accessible at the configured URL
2. If connecting to a remote Ollama service, network connectivity is available
3. The Ollama service has the required models installed or has permission to pull them
