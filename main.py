#!/usr/bin/env python3
"""LLM Benchmark CLI Entry Point.

This is a simple entry point that imports and runs the main module from its new location.
"""

import sys
from src.main import main

if __name__ == "__main__":
    sys.exit(main())
