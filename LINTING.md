# Linting and Type Checking Setup

This project uses **Ruff** for linting and formatting, and **Mypy** for static type checking, automated via **pre-commit** hooks.

## Installation

Install the required tools:

```bash
pip install ruff mypy pre-commit
```

## Setting up pre-commit hooks

Run this command once to install the hooks:

```bash
pre-commit install
```

Now, Ruff and Mypy will run automatically before each commit.

## Running checks manually

You can also run the tools manually:

```bash
ruff check --fix .
mypy --strict .
```

## Configuration

- Tool configurations are located in `pyproject.toml`.
- Pre-commit hook configuration is in `.pre-commit-config.yaml`.

## Notes

- Ruff enforces code style, sorts imports, and performs static analysis.
- Mypy enforces type safety with strict settings.
- Adjust configurations as needed for your workflow.