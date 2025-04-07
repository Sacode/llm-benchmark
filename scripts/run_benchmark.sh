#!/bin/bash
# Script to run LLM benchmarks

# Default values
CONFIG_FILE="config.yaml"
OUTPUT_DIR="results"
REPORT_NAME="benchmark_report"
DEBUG=false

# Display help message
function show_help {
    echo "Usage: $0 [options]"
    echo ""
    echo "Run LLM benchmarks using the LLM Benchmark tool."
    echo ""
    echo "Options:"
    echo "  -c, --config FILE       Path to configuration file (default: config.yaml)"
    echo "  -o, --output-dir DIR    Directory to save results (default: results)"
    echo "  -m, --model MODEL       Model to benchmark (can be specified multiple times)"
    echo "  -p, --prompt PROMPT     Prompt to use for benchmarking (can be specified multiple times)"
    echo "  -s, --system-prompt STR System prompt to set context"
    echo "  -t, --temperature NUM   Sampling temperature (default: 0.7)"
    echo "  -r, --runs NUM          Number of runs per model (default: 3)"
    echo "  -n, --report-name NAME  Base name for report files (default: benchmark_report)"
    echo "  -d, --debug             Enable debug logging"
    echo "  -h, --help              Show this help message"
    echo ""
    echo "Example:"
    echo "  $0 -c custom_config.yaml -m llama2:7b -m llama2:13b -r 5"
}

# Parse command-line arguments
MODELS=()
PROMPTS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -c|--config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        -o|--output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -m|--model)
            MODELS+=("$2")
            shift 2
            ;;
        -p|--prompt)
            PROMPTS+=("$2")
            shift 2
            ;;
        -s|--system-prompt)
            SYSTEM_PROMPT="$2"
            shift 2
            ;;
        -t|--temperature)
            TEMPERATURE="$2"
            shift 2
            ;;
        -r|--runs)
            RUNS="$2"
            shift 2
            ;;
        -n|--report-name)
            REPORT_NAME="$2"
            shift 2
            ;;
        -d|--debug)
            DEBUG=true
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            echo "Error: Unknown option $1"
            show_help
            exit 1
            ;;
    esac
done

# Build the command
CMD="python -m src.main run"

# Add options
if [ -n "$CONFIG_FILE" ]; then
    CMD="$CMD --config $CONFIG_FILE"
fi

if [ -n "$OUTPUT_DIR" ]; then
    CMD="$CMD --output-dir $OUTPUT_DIR"
fi

for model in "${MODELS[@]}"; do
    CMD="$CMD --model \"$model\""
done

for prompt in "${PROMPTS[@]}"; do
    CMD="$CMD --prompt \"$prompt\""
done

if [ -n "$SYSTEM_PROMPT" ]; then
    CMD="$CMD --system-prompt \"$SYSTEM_PROMPT\""
fi

if [ -n "$TEMPERATURE" ]; then
    CMD="$CMD --temperature $TEMPERATURE"
fi

if [ -n "$RUNS" ]; then
    CMD="$CMD --runs $RUNS"
fi

if [ -n "$REPORT_NAME" ]; then
    CMD="$CMD --report-name $REPORT_NAME"
fi

if [ "$DEBUG" = true ]; then
    CMD="$CMD --debug"
fi

# Print the command
echo "Running: $CMD"

# Execute the command
eval $CMD