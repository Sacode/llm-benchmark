# LLM Benchmark - Component Responsibilities and Architecture

## 1. ModelManager (`llm_benchmark/models/model_manager.py`)

- Manages the lifecycle of LLM models (load, unload, list, filter)
- Interfaces with Ollama adapters (CLI, API, or mock)
- Runs inference on models
- Extracts model metadata like size
- Loads models from YAML profiles

---

## 2. Analysis (`llm_benchmark/analysis/`)

- **DataAnalyzer**: Extracts model sizes and performance metrics from benchmark results, orchestrates scaling analysis
- **PowerTrendAnalyzer**: Fits power law curves (y = a * x^b) to model size vs. performance data, calculates coefficients and R²

---

## 3. Benchmarks (`llm_benchmark/benchmarks/`)

- **BenchmarkRunner**: Orchestrates running benchmarks across models/prompts, manages timing, error handling, and calls `ModelManager`
- **ResultProcessor**: Creates structured result objects, handles progress bar, formats errors

---

## 4. CLI (`llm_benchmark/cli/`)

- **BenchmarkCLI**: Loads config, coordinates components, exposes high-level operations (run, list, download)
- **commands.py**: Defines CLI commands with `click`, delegates to `BenchmarkCLI`, formats output

---

## 5. Metrics (`llm_benchmark/metrics/`)

- **MetricsCollector**: Collects raw metrics from model responses, calculates tokens/sec, averages metrics, provides data for analysis

---

## 6. Ollama Integration (`llm_benchmark/ollama/`)

- **Adapters**: Abstract base + CLI, API, and mock implementations
- **Factory**: Creates the correct adapter based on config
- **Types/Exceptions**: Data models and error classes

---

## 7. Reporting (`llm_benchmark/reporting/`)

- **ResultsReporter**: Generates JSON, Markdown, and plots from benchmark results and analysis
- Visualizes scaling trends and performance comparisons

---

## 8. Configuration & Entry Point

- **config.py**: Loads YAML configs, defines profiles
- **main.py**: CLI entry point (not yet analyzed but likely just invokes CLI commands)

---

## High-Level Architecture Diagram

```mermaid
flowchart TD
    subgraph CLI
        A1[commands.py]
        A2[BenchmarkCLI]
    end
    subgraph Core
        B1[BenchmarkRunner]
        B2[MetricsCollector]
        B3[ModelManager]
        B4[DataAnalyzer]
        B5[ResultsReporter]
    end
    subgraph Ollama
        C1[Factory]
        C2[CLI/API/Mock Adapters]
    end

    A1 --> A2
    A2 --> B1
    A2 --> B3
    A2 --> B5
    B1 --> B3
    B1 --> B2
    B1 --> B5
    B3 --> C1
    C1 --> C2
    B4 --> B5
    B2 --> B4
```

---

*Generated on 2025-04-10*
