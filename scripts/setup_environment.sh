#!/bin/bash
# Script to set up the environment for LLM benchmarking
#
# This project uses uv as the package manager for improved performance and dependency resolution.
# To install uv, run: pip install uv
# For more information, visit: https://github.com/astral-sh/uv

# Default values
PYTHON_VERSION="3.13"
VENV_NAME=".venv"
REQUIREMENTS_FILE="requirements.txt"
INSTALL_OLLAMA=false
INIT_CONFIG=true

# Display help message
function show_help {
    echo "Usage: $0 [options]"
    echo ""
    echo "Set up the environment for LLM benchmarking."
    echo ""
    echo "Options:"
    echo "  -p, --python VERSION    Python version to use (default: 3.13)"
    echo "  -v, --venv NAME         Virtual environment name (default: .venv)"
    echo "  -r, --requirements FILE Requirements file (default: requirements.txt)"
    echo "  -o, --install-ollama    Install Ollama (if not already installed)"
    echo "  -n, --no-config         Skip generating default config file"
    echo "  -h, --help              Show this help message"
    echo ""
    echo "Example:"
    echo "  $0 --python 3.11 --install-ollama"
}

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        -p|--python)
            PYTHON_VERSION="$2"
            shift 2
            ;;
        -v|--venv)
            VENV_NAME="$2"
            shift 2
            ;;
        -r|--requirements)
            REQUIREMENTS_FILE="$2"
            shift 2
            ;;
        -o|--install-ollama)
            INSTALL_OLLAMA=true
            shift
            ;;
        -n|--no-config)
            INIT_CONFIG=false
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

# Function to check if a command exists
function command_exists {
    command -v "$1" >/dev/null 2>&1
}

# Check Python version
echo "Checking Python version..."
if ! command_exists python$PYTHON_VERSION; then
    echo "Python $PYTHON_VERSION not found. Please install it first."
    exit 1
fi

# Create virtual environment using uv
echo "Creating virtual environment..."
if [ -d "$VENV_NAME" ]; then
    echo "Virtual environment already exists at $VENV_NAME."
else
    if command_exists uv; then
        uv venv $VENV_NAME --python $PYTHON_VERSION
        echo "Created virtual environment at $VENV_NAME using uv."
    else
        echo "uv not found. Please install it with: pip install uv"
        echo "Falling back to standard venv..."
        python$PYTHON_VERSION -m venv $VENV_NAME
        echo "Created virtual environment at $VENV_NAME."
    fi
fi

# Activate virtual environment
echo "Activating virtual environment..."
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
    # Windows
    source $VENV_NAME/Scripts/activate
else
    # Unix-like
    source $VENV_NAME/bin/activate
fi

# Install requirements
echo "Installing requirements..."
if command_exists uv; then
    if [ -f "pyproject.toml" ]; then
        echo "Installing dependencies from pyproject.toml..."
        uv pip install -e .
        echo "Generating lockfile from pyproject.toml..."
        uv pip freeze > requirements.lock
    elif [ -f "$REQUIREMENTS_FILE" ]; then
        echo "Installing dependencies from $REQUIREMENTS_FILE..."
        uv pip install -r $REQUIREMENTS_FILE
    else
        echo "Requirements file $REQUIREMENTS_FILE not found."
        echo "Installing basic requirements..."
        uv pip install numpy scipy pandas matplotlib pydantic click rich pytest
    fi
else
    echo "uv not found. Using pip instead..."
    if [ -f "$REQUIREMENTS_FILE" ]; then
        pip install -r $REQUIREMENTS_FILE
    else
        echo "Requirements file $REQUIREMENTS_FILE not found."
        echo "Installing basic requirements..."
        pip install numpy scipy pandas matplotlib pydantic click rich pytest
    fi
fi

# Install development dependencies
echo "Installing development dependencies..."
if command_exists uv; then
    uv pip install pytest pytest-cov black isort mypy
else
    pip install pytest pytest-cov black isort mypy
fi

# Install Ollama if requested
if [ "$INSTALL_OLLAMA" = true ]; then
    echo "Installing Ollama..."
    if command_exists ollama; then
        echo "Ollama is already installed."
    else
        if [[ "$OSTYPE" == "darwin"* ]]; then
            # macOS
            curl -fsSL https://ollama.com/install.sh | sh
        elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
            # Linux
            curl -fsSL https://ollama.com/install.sh | sh
        elif [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
            # Windows
            echo "Please download and install Ollama for Windows from https://ollama.com/download"
        else
            echo "Unsupported operating system for automatic Ollama installation."
            echo "Please install Ollama manually from https://ollama.com/download"
        fi
    fi
fi

# Initialize default configuration if requested
if [ "$INIT_CONFIG" = true ]; then
    echo "Initializing default configuration..."
    python -m src.main init
fi

# Create results directory
echo "Creating results directory..."
mkdir -p results

echo "Environment setup complete!"
echo ""
echo "To activate the virtual environment, run:"
echo "  source $VENV_NAME/bin/activate  # Unix/macOS"
echo "  source $VENV_NAME/Scripts/activate  # Windows"
echo ""
echo "To run a benchmark, use:"
echo "  python -m src.main run"
echo "  or"
echo "  ./scripts/run_benchmark.sh"
echo ""
echo "Note: This project uses uv for package management."
echo "If you need to install additional packages, use:"
echo "  uv pip install <package-name>"