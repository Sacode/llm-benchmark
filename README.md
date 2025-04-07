# LLM Benchmark

A benchmarking application for Large Language Models (LLMs) using Ollama.

## Table of Contents
- [Introduction](#introduction)
- [Installation and Setup](#installation-and-setup)
- [Package Management](#package-management)
- [Usage Guide](#usage-guide)
- [Benchmarking Methodology](#benchmarking-methodology)
- [Interpreting Results](#interpreting-results)
- [Troubleshooting](#troubleshooting)
- [Advanced Usage](#advanced-usage)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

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
- **Docker Support**: Runs in a containerized environment with integrated Ollama for consistent benchmarking across different systems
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
   uv venv
   uv pip install -e .
   ```
   This will create a virtual environment and install all required dependencies, including numpy, scipy, matplotlib, click, pyyaml, docker, requests, and tqdm.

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

3. **Integrated Ollama Support**:
   The Docker container now comes with Ollama pre-installed, eliminating the need for a separate Ollama installation. Key features include:
   
   - Ollama is automatically installed and configured during container build
   - Both the benchmark tool and Ollama run in the same container, managed by supervisord
   - Ollama API is exposed on port 11434, allowing external access if needed
   - The benchmark tool communicates with Ollama through a Unix socket for optimal performance
   - uv is used for dependency management within the container, ensuring fast and reliable package installation
   
   To access Ollama directly from outside the container:
   ```bash
   curl http://localhost:11434/api/tags
   ```
   
   This integrated approach simplifies deployment and ensures consistent benchmarking environments across different systems.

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

# Path to Ollama executable
ollama_path: ollama
```

You can customize these settings based on your specific benchmarking needs.

## Package Management

### Using uv for Package Management

LLM Benchmark now uses [uv](https://github.com/astral-sh/uv) as its package manager. uv is a fast, reliable Python package installer and resolver that significantly improves dependency management speed and reliability.

### Installing uv

If you don't have uv installed, you can install it using one of the following methods:

**Linux/macOS**:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows**:
```bash
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Using pip**:
```bash
pip install uv
```

### Basic uv Commands for this Project

1. **Create a virtual environment**:
   ```bash
   uv venv
   ```

2. **Activate the virtual environment**:
   - On Linux/macOS:
     ```bash
     source .venv/bin/activate
     ```
   - On Windows:
     ```bash
     .venv\Scripts\activate
     ```

3. **Install dependencies**:
   ```bash
   uv pip install -e .
   ```

4. **Update dependencies**:
   ```bash
   uv pip sync
   ```

5. **Add a new dependency**:
   ```bash
   uv pip install package_name
   ```

### Benefits of Using uv

- **Speed**: uv is significantly faster than traditional package managers like pip, reducing environment setup time.
- **Reliability**: Improved dependency resolution helps avoid conflicts and ensures reproducible environments.
- **Caching**: Efficient caching of packages reduces network usage and speeds up repeated installations.
- **Compatibility**: uv works with existing Python projects and requirements files without modification.
- **Modern Features**: Includes features like lockfile support, parallel downloads, and optimized dependency resolution.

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
   --ollama-path TEXT  Path to Ollama executable
   ```

3. **run**: Run benchmarks on LLM models.
   ```
   -c, --config PATH           Path to configuration file
   -o, --output-dir TEXT       Directory to save results
   --ollama-path TEXT          Path to Ollama executable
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

#### Scenario 5: Docker-based Benchmark with Integrated Ollama

```bash
cd docker
docker-compose run llm-benchmark run --model llama2:7b --model llama2:13b
```

This scenario leverages the integrated Ollama installation within the Docker container, eliminating the need for a separate Ollama setup.

## Benchmarking Methodology

LLM Benchmark uses a systematic approach to evaluate model performance:

1. **Model Selection**: The benchmark supports any model available in Ollama, allowing for comparison across different model families and sizes.

2. **Performance Metrics**:
   - **Prompt Processing Speed**: Measures how quickly the model processes input prompts (tokens per second).
   - **Response Generation Speed**: Measures how quickly the model generates output tokens (tokens per second).

3. **Statistical Robustness**: Each benchmark runs multiple iterations per model to account for variance and ensure statistical significance.

4. **Scaling Analysis**: The benchmark applies a power trend formula (y = a × x^b) to analyze how performance scales with model size, where:
   - y is the performance metric (tokens/s)
   - x is the model size (in billions of parameters)
   - a is a coefficient
   - b is the scaling exponent

5. **R² Correlation**: The benchmark calculates the R² correlation coefficient to determine how well the power trend formula fits the data.

## Interpreting Results

The benchmark generates comprehensive reports that include:

### Performance Metrics

- **Average Prompt Processing Speed**: Higher values indicate faster processing of input prompts.
- **Average Response Generation Speed**: Higher values indicate faster generation of output tokens.
- **Total Benchmark Duration**: The total time taken to run all benchmarks.

### Scaling Analysis

- **Power Trend Formula**: The formula y = a × x^b shows how performance scales with model size.
- **Scaling Exponent (b)**: 
  - b ≈ -1: Linear scaling (doubling model size halves performance)
  - b < -1: Superlinear scaling (performance degrades faster than model size increases)
  - b > -1: Sublinear scaling (performance degrades slower than model size increases)
- **R² Correlation**: Values closer to 1.0 indicate a better fit of the power trend formula to the data.

### Visualizations

- **Performance vs. Model Size**: Scatter plots with trend lines showing how performance metrics change with model size.
- **Bar Charts**: Comparing performance across different models.

## Troubleshooting

### Common Issues and Solutions

1. **Ollama Not Found**:
   - Ensure Ollama is installed and in your PATH.
   - Use the `--ollama-path` option to specify the path to the Ollama executable.

2. **Model Download Failures**:
   - Check your internet connection.
   - Ensure you have sufficient disk space.
   - Try downloading the model manually using `ollama pull <model>`.

3. **Out of Memory Errors**:
   - Reduce the number of models being benchmarked simultaneously.
   - Try smaller models if your hardware is limited.
   - Close other memory-intensive applications.

4. **Docker Issues**:
   - Ensure Docker and Docker Compose are installed correctly.
   - Check if the Docker daemon is running.
   - Increase Docker's resource allocation if needed.
   - For Ollama-related issues in the Docker container:
     - Check Ollama logs with `docker-compose logs llm-benchmark | grep ollama`
     - Verify port 11434 is not already in use on your host machine
     - Ensure the container has sufficient resources for both Ollama and the benchmark tool

### Logging and Debugging

- Use the `--debug` flag to enable detailed logging:
  ```bash
  python main.py --debug run --config config.yaml
  ```
- Check the `llm_benchmark.log` file for detailed logs.

## Advanced Usage

### Custom Model Configurations

You can benchmark custom Ollama models by first creating them with a Modelfile:

1. Create a Modelfile:
   ```
   FROM llama2:13b
   PARAMETER temperature 0.8
   ```

2. Create the model:
   ```bash
   ollama create custom-llama -f Modelfile
   ```

3. Benchmark the custom model:
   ```bash
   python main.py run --model custom-llama
   ```

### Comparing Hardware Configurations

To compare performance across different hardware:

1. Run the same benchmark on different machines:
   ```bash
   python main.py run --config standard_benchmark.yaml --report-name machine1
   ```

2. Collect the JSON reports from each machine.

3. Use a data analysis tool (like Python with pandas) to compare the results.

### Batch Benchmarking

For automated benchmarking of multiple configurations:

```bash
#!/bin/bash
# batch_benchmark.sh

# Benchmark with different max token settings
python main.py run --model llama2:7b --max-tokens 500 --report-name tokens_500
python main.py run --model llama2:7b --max-tokens 1000 --report-name tokens_1000
python main.py run --model llama2:7b --max-tokens 2000 --report-name tokens_2000

# Benchmark with different temperature settings
python main.py run --model llama2:7b --temperature 0.1 --report-name temp_01
python main.py run --model llama2:7b --temperature 0.5 --report-name temp_05
python main.py run --model llama2:7b --temperature 0.9 --report-name temp_09
```

## Project Structure

```
llm-benchmark/
├── src/
│   ├── controller/        # Benchmark controller
│   ├── models/            # Model management
│   ├── benchmarks/        # Benchmark execution
│   ├── metrics/           # Metrics collection
│   ├── analysis/          # Data analysis
│   └── reporting/         # Results reporting
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── tests/                 # Test suite
├── main.py                # CLI entry point
├── pyproject.toml         # Project configuration
└── README.md              # Documentation
```

## Contributing

Contributions to LLM Benchmark are welcome! Here's how you can contribute:

1. **Report Issues**: Report bugs or suggest features by opening an issue.
2. **Submit Pull Requests**: Submit PRs for bug fixes or new features.
3. **Improve Documentation**: Help improve the documentation.
4. **Share Results**: Share your benchmark results and insights.

Please follow these guidelines when contributing:

- Follow the existing code style and conventions.
- Write clear commit messages.
- Add tests for new features.
- Update documentation as needed.

## License

[MIT License](LICENSE)