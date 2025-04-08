from llm_benchmark.config import BenchmarkConfig
from llm_benchmark.models.model_manager import ModelManager
from llm_benchmark.benchmarks.benchmark_runner import BenchmarkRunner
from llm_benchmark.metrics.metrics_collector import MetricsCollector
from llm_benchmark.analysis.data_analyzer import DataAnalyzer
from llm_benchmark.reporting.results_reporter import ResultsReporter
from llm_benchmark.ollama.factory import create_ollama_adapter
from llm_benchmark.cli.types import (
    BenchmarkRunSummary,
    ModelListResult,
    ProfileListResult,
    DownloadSummaryResult,
)


class BenchmarkController:
    def run_benchmark(
        self,
        config_path: str,
        profile_name: str | None = None,
        mock: bool = False,
    ) -> BenchmarkRunSummary:
        config = BenchmarkConfig.load_from_yaml(config_path)
        profile = config.get_profile(profile_name)

        adapter = create_ollama_adapter(mock=mock)
        model_manager = ModelManager(adapter=adapter, profile=profile)
        metrics_collector = MetricsCollector()
        benchmark_runner = BenchmarkRunner(
            model_manager=model_manager,
            metrics_collector=metrics_collector,
            profile=profile,
        )
        data_analyzer = DataAnalyzer()
        reporter = ResultsReporter()

        benchmark_results = benchmark_runner.run_benchmark_suite()
        analysis_results = data_analyzer.analyze_benchmark_results(benchmark_results)
        report = reporter.generate_full_report(benchmark_results, analysis_results)

        return BenchmarkRunSummary(
            benchmark_results=benchmark_results,
            analysis_results=analysis_results,
            report=report,
        )

    def list_models(
        self,
        config_path: str,
        mock: bool = False,
    ) -> ModelListResult:
        config = BenchmarkConfig.load_from_yaml(config_path)
        profile = config.get_profile()

        adapter = create_ollama_adapter(mock=mock)
        model_manager = ModelManager(adapter=adapter, profile=profile)
        models = model_manager.get_models_to_benchmark()

        return ModelListResult(models=models)

    def list_profiles(
        self,
        config_path: str,
    ) -> ProfileListResult:
        config = BenchmarkConfig.load_from_yaml(config_path)
        profiles = config.list_profiles()

        return ProfileListResult(profiles=profiles)

    def download_models(
        self,
        profile_name: str,
        config_path: str,
        mock: bool = False,
    ) -> DownloadSummaryResult:
        config = BenchmarkConfig.load_from_yaml(config_path)
        profile = config.get_profile(profile_name)

        adapter = create_ollama_adapter(mock=mock)
        model_manager = ModelManager(adapter=adapter, profile=profile)
        download_summary = model_manager.download_models()

        return DownloadSummaryResult(**download_summary)
