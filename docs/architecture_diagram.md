```mermaid
graph LR
    cli --> config
    cli --> benchmarks
    cli --> analysis
    cli --> reporting
    cli --> models

    config --> ollama.types
    models --> ollama

    benchmarks --> metrics

    analysis --> metrics

    reporting --> metrics

    ollama --> ollama.api_adapter
    ollama --> ollama.cli_adapter
    ollama --> ollama.mock_adapter
```
