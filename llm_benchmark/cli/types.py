from __future__ import annotations

from pydantic import BaseModel

from llm_benchmark.ollama.types import ModelInfo as OllamaModelInfo

__all__ = [
    "BenchmarkRunSummary",
    "DownloadSummaryResult",
    "ModelDisplayInfo",
    "ModelListResult",
    "ProfileInfo",
    "ProfileListResult",
    "ReportFilePaths",
    "ScalingAnalysis",
    "create_benchmark_summary",
    "create_model_display_info",
]


class ProfileInfo(BaseModel):
    model_config = {"strict": True}

    name: str
    is_default: bool
    models: list[str]
    prompts_count: int
    runs_per_model: int
    report_name: str


class ProfileListResult(BaseModel):
    model_config = {"strict": True}

    profiles: list[ProfileInfo]
    output_dir: str
    ollama_path: str


class ScalingAnalysis(BaseModel):
    model_config = {"strict": True}

    coefficient_a: float
    exponent_b: float
    r_squared: float


class ReportFilePaths(BaseModel):
    model_config = {"strict": True}

    prompt: str | None = None
    response: str | None = None
    raw: str | None = None
    output_dir: str | None = None


class BenchmarkRunSummary(BaseModel):
    model_config = {"strict": True}

    profile_name: str
    output_dir: str
    ollama_path: str
    models_tested: list[str]
    total_duration: float
    report_files: ReportFilePaths
    prompt_analysis: ScalingAnalysis | None = None
    response_analysis: ScalingAnalysis | None = None


def create_benchmark_summary(
    controller_result: object,
    profile_name: str,
    output_dir: str,
    ollama_path: str,
) -> BenchmarkRunSummary:
    report_files_dict: dict[str, str | None] = {}
    if hasattr(controller_result, "report_files"):
        report_files_dict = controller_result.report_files.model_dump()
    report_files = ReportFilePaths(**{
        key: value
        for key, value in report_files_dict.items()
        if value is not None and key in ("prompt", "response", "raw", "output_dir")
    })

    prompt_analysis: ScalingAnalysis | None = None
    if (
        hasattr(controller_result, "prompt_analysis")
        and controller_result.prompt_analysis
    ):
        analysis_dict: dict[str, float] = controller_result.prompt_analysis
        prompt_analysis = ScalingAnalysis(
            coefficient_a=analysis_dict["coefficient_a"],
            exponent_b=analysis_dict["exponent_b"],
            r_squared=analysis_dict["r_squared"],
        )

    response_analysis: ScalingAnalysis | None = None
    if (
        hasattr(controller_result, "response_analysis")
        and controller_result.response_analysis
    ):
        response_analysis_dict: dict[str, float] = controller_result.response_analysis
        response_analysis = ScalingAnalysis(
            coefficient_a=response_analysis_dict["coefficient_a"],
            exponent_b=response_analysis_dict["exponent_b"],
            r_squared=response_analysis_dict["r_squared"],
        )

    return BenchmarkRunSummary(
        profile_name=profile_name,
        output_dir=output_dir,
        ollama_path=ollama_path,
        models_tested=(
            controller_result.models if hasattr(controller_result, "models") else []
        ),
        total_duration=(
            controller_result.total_duration
            if hasattr(controller_result, "total_duration")
            else 0.0
        ),
        report_files=report_files,
        prompt_analysis=prompt_analysis,
        response_analysis=response_analysis,
    )


class ModelDisplayInfo(BaseModel):
    model_config = {"strict": True}

    name: str
    size: str
    modified: str


def create_model_display_info(ollama_model: OllamaModelInfo) -> ModelDisplayInfo:
    return ModelDisplayInfo(
        name=ollama_model.name,
        size=ollama_model.size,
        modified=ollama_model.modified,
    )


class ModelListResult(BaseModel):
    model_config = {"strict": True}

    models: list[ModelDisplayInfo]


class DownloadSummaryResult(BaseModel):
    model_config = {"strict": True}

    downloaded: list[str]
    skipped: list[str]
    failed: list[str]
