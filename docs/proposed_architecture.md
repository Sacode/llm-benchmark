# Proposed Architecture for LLM Benchmark

This document outlines a refined architecture for the LLM Benchmark project, based on analysis of the existing components. The goal is to improve modularity, testability, and maintainability by clearly defining component responsibilities and introducing a dedicated controller layer.

## Rationale

The current architecture, while functional, concentrates significant orchestration logic within the `BenchmarkCLI` class. This leads to high coupling between the command-line interface and the core application logic, making testing and modifications more complex.

The proposed architecture introduces a dedicated **Controller Layer** (`BenchmarkController`) to manage the overall workflow, decoupling the CLI from the core business logic. It leverages the existing modular components and the `BaseOllamaAdapter` abstraction for interactions with Ollama.

## Proposed Dependency Diagram

This diagram reflects the proposed structure with a dedicated controller:

```mermaid
graph TD
    subgraph CLI Layer [User Interface]
        cli(CLI Commands - click)
    end

    subgraph Controller Layer [Orchestration]
        controller(BenchmarkController)
    end

    subgraph Core Logic Layer [Business Logic]
        config(Config)
        models(ModelManager)
        benchmarks(BenchmarkRunner)
        metrics(MetricsCollector)
        analysis(DataAnalyzer)
        reporting(ResultsReporter)
    end

    subgraph Service/Adapter Layer [External Interactions]
        ollama_factory(Ollama Factory)
        ollama_interface(BaseOllamaAdapter)
        ollama_adapters(Ollama Adapters)
    end

    %% Dependencies
    cli --> controller

    controller --> config
    controller --> models
    controller --> benchmarks
    controller --> metrics
    controller --> analysis
    controller --> reporting
    controller --> ollama_factory

    benchmarks --> models
    benchmarks --> metrics

    analysis --> metrics

    reporting --> metrics
    reporting --> analysis

    models --> ollama_interface

    ollama_factory --> ollama_interface
    ollama_adapters --> ollama_interface
```

## Key Components and Responsibilities

1. **CLI Layer (`llm_benchmark/cli/commands.py`)**:
    * Uses `click` to define user-facing commands and parse arguments.
    * Instantiates the `BenchmarkController`.
    * Invokes methods on the controller to execute actions.
    * Formats and displays results/errors to the user.

2. **Controller Layer (`BenchmarkController` - *New*)**:
    * Acts as the central orchestrator for benchmark runs.
    * Loads configuration (`Config`).
    * Initializes and coordinates core components (`ModelManager`, `BenchmarkRunner`, `MetricsCollector`, `DataAnalyzer`, `ResultsReporter`).
    * Manages the overall workflow: model selection/download, benchmark execution, data analysis, report generation.
    * Handles high-level error management.

3. **Core Logic Layer**:
    * **`Config` (`llm_benchmark/config.py`)**: Loads and provides access to benchmark configurations and profiles from YAML.
    * **`ModelManager` (`llm_benchmark/models/`)**: Manages LLM lifecycle (list, load, unload, run), interfaces with Ollama via adapters, extracts metadata.
    * **`BenchmarkRunner` (`llm_benchmark/benchmarks/`)**: Executes benchmark iterations, manages timing, interacts with `ModelManager` and `MetricsCollector`, handles run-level errors.
    * **`MetricsCollector` (`llm_benchmark/metrics/`)**: Collects raw performance data per run, calculates tokens/sec, computes averages across runs.
    * **`DataAnalyzer` (`llm_benchmark/analysis/`)**: Extracts data for scaling analysis, performs power law fitting (`PowerTrendAnalyzer`).
    * **`ResultsReporter` (`llm_benchmark/reporting/`)**: Generates final reports (JSON, Markdown, plots) from benchmark results and analysis.

4. **Service/Adapter Layer (`llm_benchmark/ollama/`)**:
    * **`BaseOllamaAdapter`**: Defines the abstract interface for interacting with Ollama.
    * **`Ollama Adapters`**: Concrete implementations (CLI, API, Mock) of the base adapter.
    * **`Ollama Factory`**: Creates and returns the appropriate adapter instance based on configuration.

## Benefits

* **Improved Separation of Concerns:** Clear distinction between UI, orchestration, core logic, and external service interaction.
* **Reduced Coupling:** Decouples the CLI from core logic, making components more independent.
* **Enhanced Testability:** Controller and core logic can be tested independently of the CLI. Ollama interactions are easily mockable via the base adapter.
* **Increased Maintainability:** Modular structure simplifies understanding, modification, and extension (e.g., adding new adapters, metrics, or reporting formats).
