# LLM Benchmarking Application Architecture

## 1. System Overview

The LLM benchmarking application will test the performance of different sized LLM models (specifically from the Gemma 3 and Qwen 2.5 families) using Ollama as the LLM server. The application will run as a Docker container, measure prompt_token/s and response_token/s metrics, and apply a power trend formula to analyze how performance scales with model size.

### Component Diagram

```mermaid
graph TD
    subgraph "Docker Container"
        A[Benchmark Controller] --> B[Model Manager]
        A --> C[Benchmark Runner]
        C --> D[Metrics Collector]
        D --> E[Data Analyzer]
        E --> F[Results Reporter]
        B <--> G[Ollama CLI Interface]
    end
    
    G <-.->|subprocess| H[Ollama Server]
    
    subgraph "Host System"
        H
        I[Hardware Resources]
    end
    
    H --- I
```

## 2. Component Details

### 2.1 Benchmark Controller

- **Purpose**: Orchestrates the entire benchmarking process
- **Responsibilities**:
  - Initializes the benchmarking environment
  - Manages the execution flow
  - Coordinates between other components
  - Handles error conditions and recovery

### 2.2 Model Manager

- **Purpose**: Manages the LLM models to be benchmarked
- **Responsibilities**:
  - Maintains a registry of models to be tested
  - Retrieves model metadata (size, parameters, etc.)
  - Ensures models are properly loaded/unloaded
  - Tracks model states during benchmarking

### 2.3 Ollama CLI Interface

- **Purpose**: Interfaces with the Ollama server via CLI commands
- **Responsibilities**:
  - Executes Ollama CLI commands via subprocess
  - Parses command outputs
  - Handles command errors and retries
  - Manages the communication protocol with Ollama

### 2.4 Benchmark Runner

- **Purpose**: Executes the actual benchmarking tests
- **Responsibilities**:
  - Prepares test prompts and scenarios
  - Executes inference requests
  - Times operations precisely
  - Collects raw performance data

### 2.5 Metrics Collector

- **Purpose**: Collects and processes raw performance data
- **Responsibilities**:
  - Calculates prompt_token/s and response_token/s
  - Aggregates metrics across test runs
  - Normalizes data for analysis
  - Handles outliers and statistical processing

### 2.6 Data Analyzer

- **Purpose**: Analyzes collected metrics using statistical methods
- **Responsibilities**:
  - Applies the power trend formula (y = a × x^b)
  - Calculates R² correlation coefficient
  - Generates performance curves
  - Identifies performance patterns and anomalies

### 2.7 Results Reporter

- **Purpose**: Formats and outputs benchmark results
- **Responsibilities**:
  - Generates tables, charts, and graphs
  - Exports results to various formats (JSON, CSV, etc.)
  - Creates summary reports
  - Visualizes performance trends

## 3. Data Flow

```mermaid
sequenceDiagram
    participant User
    participant Controller as Benchmark Controller
    participant ModelMgr as Model Manager
    participant OllamaIF as Ollama CLI Interface
    participant Ollama as Ollama Server
    participant Runner as Benchmark Runner
    participant Collector as Metrics Collector
    participant Analyzer as Data Analyzer
    participant Reporter as Results Reporter
    
    User->>Controller: Start benchmarking
    Controller->>ModelMgr: Get models to benchmark
    ModelMgr->>OllamaIF: List available models
    OllamaIF->>Ollama: Execute 'ollama list'
    Ollama-->>OllamaIF: Return model list
    OllamaIF-->>ModelMgr: Return filtered models
    ModelMgr-->>Controller: Return benchmark models
    
    loop For each model
        Controller->>ModelMgr: Load model
        ModelMgr->>OllamaIF: Load model
        OllamaIF->>Ollama: Execute 'ollama pull'
        Ollama-->>OllamaIF: Model loaded
        OllamaIF-->>ModelMgr: Model ready
        
        Controller->>Runner: Run benchmark tests
        Runner->>OllamaIF: Execute inference
        OllamaIF->>Ollama: Execute 'ollama run'
        Ollama-->>OllamaIF: Return inference results
        OllamaIF-->>Runner: Return timing data
        
        Runner->>Collector: Submit raw metrics
        Collector->>Collector: Process metrics
        Collector-->>Controller: Return processed metrics
        
        Controller->>ModelMgr: Unload model
        ModelMgr->>OllamaIF: Unload model
        OllamaIF->>Ollama: Stop model
        Ollama-->>OllamaIF: Model unloaded
        OllamaIF-->>ModelMgr: Model unloaded
    end
    
    Controller->>Analyzer: Analyze all metrics
    Analyzer->>Analyzer: Apply power trend formula
    Analyzer->>Analyzer: Calculate R²
    Analyzer-->>Controller: Return analysis results
    
    Controller->>Reporter: Generate reports
    Reporter->>Reporter: Format results
    Reporter-->>Controller: Return formatted reports
    Controller-->>User: Present benchmark results
```

## 4. Technologies and Libraries

### 4.1 Core Technologies

- **Python 3.13**: Main programming language
- **Docker**: Containerization platform
- **Ollama**: LLM server for running models

### 4.2 Python Libraries

- **subprocess**: For executing Ollama CLI commands
- **numpy**: For numerical computations and array operations
- **scipy**: For scientific computing, especially curve fitting
- **pandas**: For data manipulation and analysis
- **matplotlib/seaborn**: For data visualization
- **pydantic**: For data validation and settings management
- **typer/click**: For CLI interface
- **rich**: For enhanced terminal output
- **pytest**: For testing

## 5. Docker Configuration

The application will run in a Docker container with the following configuration:

```mermaid
graph TD
    subgraph "Host System"
        A[Ollama Server]
        B[Hardware Resources]
    end
    
    subgraph "Docker Container"
        C[LLM Benchmark App]
    end
    
    C <-->|Socket Mount| A
    A --- B
```

### 5.1 Dockerfile Components

- Base image: Python 3.13-slim
- Required system dependencies
- Python dependencies installation
- Application code
- Volume mounts for:
  - Ollama socket connection
  - Results output directory
- Entrypoint configuration

### 5.2 Docker-Ollama Interaction

- The Docker container will communicate with the Ollama server running on the host
- The Ollama socket will be mounted into the container
- The container will execute Ollama CLI commands that communicate with the host's Ollama server
- This approach avoids running Ollama inside the container

## 6. Benchmark Execution Process

### 6.1 Benchmark Configuration

- Model selection (Gemma 3 and Qwen 2.5 families)
- Test prompts definition
- Number of iterations per model
- Warm-up runs configuration
- Output format selection

### 6.2 Execution Steps

The benchmark execution follows these sequential steps:

1. Initialize the benchmarking environment
2. Discover available models from specified families
3. For each model:
   - Load the model
   - Run warm-up iterations
   - Execute benchmark iterations
   - Collect timing data
   - Calculate prompt_token/s and response_token/s
   - Unload the model
4. Analyze results across all models
5. Apply power trend formula (as defined in Section 7)
6. Calculate R² correlation coefficient
7. Generate reports and visualizations

## 7. Power Trend Formula Application

The application will apply the power trend formula (y = a × x^b) to analyze how performance scales with model size:

```mermaid
graph LR
    A[Collect Raw Metrics] --> B[Plot Data Points]
    B --> C[Apply Curve Fitting]
    C --> D[Extract a and b Parameters]
    D --> E[Calculate R²]
    E --> F[Generate Performance Curve]
```

### 7.1 Implementation Details

- **x**: Model size (in parameters)
- **y**: Performance metric (prompt_token/s or response_token/s)
- **a**: Base performance coefficient (to be determined)
- **b**: Scaling exponent (typically negative, to be determined)
- **R²**: Coefficient of determination (correlation strength)

### 7.2 Analysis Process

1. Collect performance metrics for each model size
2. Apply logarithmic transformation to linearize the power relationship
3. Use linear regression on the transformed data
4. Extract the parameters a and b
5. Calculate R² to determine correlation strength
6. Generate the performance curve using the derived formula

## 8. Results Collection and Reporting

### 8.1 Metrics Storage

- Raw metrics stored in structured format (JSON/CSV)
- Processed metrics with statistical analysis
- Model metadata linked to performance results

### 8.2 Visualization Types

- Performance vs. Model Size scatter plots
- Power trend curve overlays
- Bar charts for comparative analysis
- Heat maps for parameter sensitivity

### 8.3 Report Components

- Executive summary
- Detailed metrics tables
- Performance visualizations
- Power trend formula parameters
- R² correlation analysis
- Comparative analysis between model families

## 9. Project Structure

```
llm-benchmark/
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── README.md
├── src/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── controller/
│   │   ├── __init__.py
│   │   └── benchmark_controller.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── model_manager.py
│   ├── ollama/
│   │   ├── __init__.py
│   │   └── ollama_interface.py
│   ├── benchmarks/
│   │   ├── __init__.py
│   │   ├── benchmark_runner.py
│   │   └── test_prompts.py
│   ├── metrics/
│   │   ├── __init__.py
│   │   └── metrics_collector.py
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── data_analyzer.py
│   │   └── power_trend.py
│   └── reporting/
│       ├── __init__.py
│       └── results_reporter.py
├── tests/
│   ├── __init__.py
│   ├── test_model_manager.py
│   ├── test_ollama_interface.py
│   ├── test_benchmark_runner.py
│   ├── test_metrics_collector.py
│   └── test_data_analyzer.py
└── scripts/
    ├── run_benchmark.sh
    └── setup_environment.sh
```

## 10. Extensibility and Future Considerations

### 10.1 Extensibility Points

- Support for additional model families
- Additional performance metrics
- Alternative analysis methods
- Integration with monitoring tools
- Support for distributed benchmarking

### 10.2 Future Enhancements

- Web dashboard for results visualization
- Continuous benchmarking with historical tracking
- Comparative analysis against industry benchmarks
- Hardware-specific optimizations
- Integration with CI/CD pipelines
