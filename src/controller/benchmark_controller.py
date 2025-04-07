"""Benchmark Controller for LLM Benchmark.

This module provides the main controller for coordinating the benchmarking process.
"""

import logging
import os
import time
from typing import Dict, List, Any, Optional, Tuple

from src.config import load_config, save_config, generate_default_config, BenchmarkConfig
from src.models.model_manager import ModelManager
from src.metrics.metrics_collector import MetricsCollector
from src.benchmarks.benchmark_runner import BenchmarkRunner
from src.analysis.data_analyzer import DataAnalyzer
from src.reporting.results_reporter import ResultsReporter
from src.benchmarks.test_prompts import get_default_prompts

logger = logging.getLogger(__name__)

class BenchmarkController:
    """Controller for LLM benchmarking process."""

    def __init__(
        self,
        config_path: str = "config.yaml",
        profile_name: Optional[str] = None,
        use_mock: bool = False,
    ):
        """Initialize the BenchmarkController.

        Args:
            config_path: Path to the configuration file.
            profile_name: Profile to use from configuration. If None, uses the default profile.
            use_mock: Whether to use the mock Ollama interface for testing.
        """
        logger.debug(f"Initializing BenchmarkController with config_path={config_path}, profile_name={profile_name}, use_mock={use_mock}")
        self.use_mock = use_mock
        self.config_path = config_path
        
        # Load configuration
        try:
            self.config_obj = load_config(config_path)
            self.config = self.config_obj.dict()
            logger.info(f"Loaded configuration from {config_path}")
        except Exception as e:
            logger.error(f"Failed to load configuration from {config_path}: {e}")
            logger.info("Using default configuration")
            self.config_obj = BenchmarkConfig()
            self.config = self.config_obj.dict()
        
        # Get profile
        try:
            self.profile_name = profile_name or self.config_obj.default_profile["default_profile"]
            self.profile = self.config_obj.get_profile(self.profile_name)
            self.profile_dict = self.profile.dict()
            logger.info(f"Using profile: {self.profile_name}")
        except ValueError as e:
            logger.error(f"{e}")
            logger.info(f"Using default profile: {self.config['default_profile']}")
            self.profile_name = self.config["default_profile"]
            self.profile = self.config_obj.get_profile()
            self.profile_dict = self.profile.dict()
        
        # Get common settings
        self.output_dir = self.config["common"]["output_dir"]
        
        # Get Ollama configuration
        # For backward compatibility, check if the new structure exists
        if "ollama" in self.config["common"]:
            self.ollama_config = self.config["common"]["ollama"]
        else:
            # Create Ollama config from legacy ollama_path
            self.ollama_config = {
                "mode": "cli",
                "path": self.config["common"].get("ollama_path", "ollama"),
                "url": "http://localhost:11434/api"
            }
            logger.warning("Using legacy ollama_path configuration. Consider updating to the new ollama configuration structure.")
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Initialize components
        self.model_manager = ModelManager(ollama_config=self.ollama_config, use_mock=self.use_mock)
        self.metrics_collector = MetricsCollector()
        self.benchmark_runner = BenchmarkRunner(
            model_manager=self.model_manager,
            metrics_collector=self.metrics_collector,
        )
        self.data_analyzer = DataAnalyzer()
        self.results_reporter = ResultsReporter(output_dir=self.output_dir)
        
        # Configuration is already loaded in the initialization

    def load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from a YAML file.

        Args:
            config_path: Path to the configuration file.

        Returns:
            Configuration dictionary.
        """
        try:
            config = load_config(config_path)
            self.config = config.dict()
            logger.info(f"Loaded configuration from {config_path}")
            return self.config
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            raise RuntimeError(f"Failed to load configuration: {e}")

    def save_config(self, config_path: str) -> None:
        """Save configuration to a YAML file.

        Args:
            config_path: Path to save the configuration file.
        """
        try:
            config = BenchmarkConfig(**self.config)
            save_config(config, config_path)
            logger.info(f"Saved configuration to {config_path}")
        except Exception as e:
            logger.error(f"Failed to save configuration: {e}")
            raise RuntimeError(f"Failed to save configuration: {e}")

    def run_benchmark(self) -> Dict[str, Any]:
        """Run a benchmark using the selected profile.

        Returns:
            Dictionary containing benchmark results and report paths.
        """
        logger.info(f"Running benchmark with profile: {self.profile_name}")
        logger.info(f"Common settings: output_dir={self.output_dir}, ollama_path={self.ollama_path}")
        
        # Get settings from the profile
        models = self.profile_dict["models"]
        prompts = self.profile_dict["prompts"]
        system_prompt = self.profile_dict["system_prompt"]
        temperature = self.profile_dict["temperature"]
        max_tokens = self.profile_dict["max_tokens"]
        runs_per_model = self.profile_dict["runs_per_model"]
        report_name = self.profile_dict["report_name"]
        
        # Check for family prefixes (optional feature)
        family_prefixes = self.config.get("family_prefixes", [])
        if family_prefixes:
            # Get models to benchmark from ModelManager based on family prefixes
            models = self.model_manager.get_models_to_benchmark(family_prefixes)
            if not models:
                raise ValueError("No models found matching the specified family prefixes")
        
        # Log benchmark parameters
        logger.info(f"Starting benchmark with {len(models)} models and {len(prompts)} prompts")
        logger.info(f"Models: {', '.join(models)}")
        
        # Initialize results structure
        benchmark_results = {
            "models": models,
            "prompts": prompts,
            "system_prompt": system_prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "runs_per_model": runs_per_model,
            "benchmark_results": [],
        }
        
        # Start timing
        start_time = time.time()
        
        # Run benchmarks for each model
        for model_name in models:
            try:
                # Load the model
                logger.info(f"Loading model: {model_name}")
                model_info = self.model_manager.load_model(model_name)
                
                # Run the benchmark for this model
                model_results = self.benchmark_runner.run_benchmark_suite(
                    models=[model_name],
                    prompts=prompts,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    runs_per_model=runs_per_model,
                )
                
                # Process metrics for this model
                processed_metrics = self.metrics_collector.process_metrics(model_name)
                
                # Add processed metrics to the model results
                if model_results["benchmark_results"]:
                    model_results["benchmark_results"][0]["average_metrics"] = processed_metrics.get("average_metrics", {})
                    benchmark_results["benchmark_results"].append(model_results["benchmark_results"][0])
                
                # Unload the model
                logger.info(f"Unloading model: {model_name}")
                self.model_manager.unload_model(model_name)
                
            except Exception as e:
                logger.error(f"Benchmark failed for model {model_name}: {e}")
                benchmark_results["benchmark_results"].append({
                    "model_name": model_name,
                    "error": str(e),
                })
        
        # End timing
        end_time = time.time()
        benchmark_results["total_duration"] = end_time - start_time
        
        # Extract model sizes and performance metrics for analysis
        model_size_data = self.model_manager.extract_model_sizes(models)
        
        # Get performance metrics from the metrics collector
        prompt_performance, response_performance = self.metrics_collector.get_performance_metrics(models)
        
        # Prepare model sizes for analysis
        model_sizes = [size for _, size in model_size_data if size > 0]
        
        # Analyze scaling for prompt processing
        prompt_analysis = None
        if len(model_sizes) >= 2 and len(prompt_performance) == len(model_sizes):
            try:
                prompt_analysis = self.data_analyzer.analyze_scaling_efficiency(
                    model_sizes=model_sizes,
                    performance_metrics=prompt_performance,
                    metric_name="Prompt Processing Speed (tokens/s)",
                )
            except Exception as e:
                logger.error(f"Failed to analyze prompt processing scaling: {e}")
        
        # Analyze scaling for response generation
        response_analysis = None
        if len(model_sizes) >= 2 and len(response_performance) == len(model_sizes):
            try:
                response_analysis = self.data_analyzer.analyze_scaling_efficiency(
                    model_sizes=model_sizes,
                    performance_metrics=response_performance,
                    metric_name="Response Generation Speed (tokens/s)",
                )
            except Exception as e:
                logger.error(f"Failed to analyze response generation scaling: {e}")
        
        # Generate reports
        report_files = {}
        
        if prompt_analysis:
            prompt_report = self.results_reporter.generate_full_report(
                benchmark_results=benchmark_results,
                analysis_results=prompt_analysis,
                report_name=f"{report_name}_prompt",
            )
            report_files["prompt"] = prompt_report
        
        if response_analysis:
            response_report = self.results_reporter.generate_full_report(
                benchmark_results=benchmark_results,
                analysis_results=response_analysis,
                report_name=f"{report_name}_response",
            )
            report_files["response"] = response_report
        
        # Save raw benchmark results
        json_path = self.results_reporter.save_json_report(
            benchmark_results,
            f"{report_name}_raw.json",
        )
        report_files["raw"] = json_path
        
        # Return combined results
        return {
            "benchmark_results": benchmark_results,
            "prompt_analysis": prompt_analysis,
            "response_analysis": response_analysis,
            "report_files": report_files,
        }

    def generate_default_config(self, config_path: str) -> Dict[str, Any]:
        """Generate a default configuration file with multiple profiles.

        Args:
            config_path: Path to save the configuration file.

        Returns:
            Default configuration dictionary.
        """
        try:
            config = generate_default_config(config_path)
            logger.info(f"Generated default configuration at {config_path}")
            return config.dict()
        except Exception as e:
            logger.error(f"Failed to generate default configuration: {e}")
            raise RuntimeError(f"Failed to generate default configuration: {e}")