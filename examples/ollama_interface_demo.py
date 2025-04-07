"""Demonstration of OllamaInterface usage in both CLI and API modes.

This script demonstrates how to use the OllamaInterface with both CLI and API modes.
It provides examples of common operations like listing models, running models,
pulling models, and unloading models.

Usage:
    python examples/ollama_interface_demo.py --mode [cli|api] --operation [list|run|pull|unload]

Example:
    python examples/ollama_interface_demo.py --mode api --operation list
    python examples/ollama_interface_demo.py --mode cli --operation run
"""

import argparse
import json
import logging
import os
import sys
import time
from typing import Dict, Any, List

# Add the project root to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.ollama.ollama_interface import OllamaInterface, OllamaMode

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


def demo_list_models(interface: OllamaInterface) -> None:
    """Demonstrate listing models.
    
    Args:
        interface: OllamaInterface instance
    """
    logger.info(f"Listing models using {interface.mode} mode...")
    
    try:
        models = interface.list_models()
        logger.info(f"Found {len(models)} models")
        
        # Display models in a table format
        print("\nAvailable Models:")
        print(f"{'Name':<30} {'Size':<15} {'Modified At':<25}")
        print("-" * 70)
        
        for model in models:
            name = model.get('name', 'Unknown')
            size = model.get('size', 0)
            size_str = f"{size / (1024 * 1024):.2f} MB" if size else "Unknown"
            modified_at = model.get('modified_at', 'Unknown')
            
            print(f"{name:<30} {size_str:<15} {modified_at:<25}")
        
        print("\n")
    except Exception as e:
        logger.error(f"Failed to list models: {e}")


def demo_run_model(interface: OllamaInterface, model_name: str, prompt: str) -> None:
    """Demonstrate running a model.
    
    Args:
        interface: OllamaInterface instance
        model_name: Name of the model to run
        prompt: Prompt to send to the model
    """
    logger.info(f"Running model '{model_name}' using {interface.mode} mode...")
    logger.info(f"Prompt: '{prompt}'")
    
    try:
        start_time = time.time()
        response = interface.run_model(
            model_name=model_name,
            prompt=prompt,
            temperature=0.7,
            max_tokens=100
        )
        duration = time.time() - start_time
        
        logger.info(f"Response received in {duration:.2f} seconds")
        
        # Display the response
        print("\nModel Response:")
        print("-" * 50)
        print(response.get('response', 'No response'))
        print("-" * 50)
        
        # Display metrics
        print("\nPerformance Metrics:")
        print(f"Total Duration: {response.get('total_duration', 'N/A')}")
        print(f"Load Duration: {response.get('load_duration', 'N/A')}")
        print(f"Prompt Eval Count: {response.get('prompt_eval_count', 'N/A')}")
        print(f"Prompt Eval Duration: {response.get('prompt_eval_duration', 'N/A')}")
        print(f"Eval Count: {response.get('eval_count', 'N/A')}")
        print(f"Eval Duration: {response.get('eval_duration', 'N/A')}")
        print("\n")
    except Exception as e:
        logger.error(f"Failed to run model: {e}")


def demo_pull_model(interface: OllamaInterface, model_name: str) -> None:
    """Demonstrate pulling a model.
    
    Args:
        interface: OllamaInterface instance
        model_name: Name of the model to pull
    """
    logger.info(f"Pulling model '{model_name}' using {interface.mode} mode...")
    
    try:
        start_time = time.time()
        interface.pull_model(model_name)
        duration = time.time() - start_time
        
        logger.info(f"Model pulled in {duration:.2f} seconds")
        print(f"\nSuccessfully pulled model: {model_name}\n")
    except Exception as e:
        logger.error(f"Failed to pull model: {e}")


def demo_unload_model(interface: OllamaInterface, model_name: str) -> None:
    """Demonstrate unloading a model.
    
    Args:
        interface: OllamaInterface instance
        model_name: Name of the model to unload
    """
    logger.info(f"Unloading model '{model_name}' using {interface.mode} mode...")
    
    try:
        interface.unload_model(model_name)
        logger.info(f"Model unloaded successfully")
        print(f"\nSuccessfully unloaded model: {model_name}\n")
    except Exception as e:
        logger.error(f"Failed to unload model: {e}")


def main():
    """Main function to run the demonstration."""
    parser = argparse.ArgumentParser(description='Demonstrate OllamaInterface usage')
    parser.add_argument('--mode', type=str, choices=['cli', 'api'], default='api',
                        help='Interface mode to use (default: api)')
    parser.add_argument('--operation', type=str, choices=['list', 'run', 'pull', 'unload'], default='list',
                        help='Operation to demonstrate (default: list)')
    parser.add_argument('--model', type=str, default='qwen2.5:0.5b-instruct-q4_K_M',
                        help='Model to use for operations (default: qwen2.5:0.5b-instruct-q4_K_M)')
    parser.add_argument('--prompt', type=str, default='Explain what is a large language model in one sentence.',
                        help='Prompt to use for run operation')
    parser.add_argument('--ollama-path', type=str, default='ollama',
                        help='Path to Ollama CLI executable (for CLI mode)')
    parser.add_argument('--ollama-url', type=str, default='http://localhost:11434/api',
                        help='URL to Ollama API service (for API mode)')
    
    args = parser.parse_args()
    
    logger.info(f"Starting OllamaInterface demonstration in {args.mode.upper()} mode")
    
    try:
        # Create OllamaInterface instance
        interface = OllamaInterface(
            mode=args.mode,
            ollama_path=args.ollama_path,
            ollama_url=args.ollama_url
        )
        logger.info(f"OllamaInterface initialized in {args.mode.upper()} mode")
        
        # Run the requested operation
        if args.operation == 'list':
            demo_list_models(interface)
        elif args.operation == 'run':
            demo_run_model(interface, args.model, args.prompt)
        elif args.operation == 'pull':
            demo_pull_model(interface, args.model)
        elif args.operation == 'unload':
            demo_unload_model(interface, args.model)
        
        logger.info("Demonstration completed successfully")
    except Exception as e:
        logger.error(f"Demonstration failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()