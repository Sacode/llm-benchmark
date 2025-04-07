FROM python:3.13-slim

# This project uses uv as the package manager for improved performance and dependency resolution.
# For more information, visit: https://github.com/astral-sh/uv

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    wget \
    gnupg \
    lsb-release \
    supervisor \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama
RUN curl -fsSL https://ollama.com/install.sh | sh

# Copy application files
COPY . /app/

# Install uv and Python dependencies
RUN pip install --no-cache-dir uv && \
    uv pip install --no-cache-dir -e . && \
    uv pip freeze > requirements.lock

# Create results directory
RUN mkdir -p /app/results

# Create directory for Ollama socket
RUN mkdir -p /var/run/ollama

# Set up supervisor to manage Ollama service
COPY docker/supervisord.conf /etc/supervisor/conf.d/supervisord.conf

# Set environment variables
ENV PYTHONUNBUFFERED=1

# Set environment variables for Ollama socket communication
ENV OLLAMA_HOST=unix:///var/run/ollama/ollama.sock

# Change entrypoint to use supervisor
ENTRYPOINT ["/usr/bin/supervisord", "-c", "/etc/supervisor/conf.d/supervisord.conf"]

# Default command (passed to the application)
CMD ["--help"]