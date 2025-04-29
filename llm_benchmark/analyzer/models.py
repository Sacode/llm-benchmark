"""Data models and schemas for benchmark analysis."""

import pandera as pa


class PreprocessedDataSchema(pa.DataFrameModel):
    """Schema for preprocessed benchmark data."""

    model_name: str = pa.Field()
    model_size_b: float = pa.Field(ge=0)
    model_bits_per_param: int = pa.Field(ge=0)
    context_length: int = pa.Field(ge=0)
    batch_size: int = pa.Field(ge=0)
    prompt_length: int = pa.Field(ge=0)
    output_length: int = pa.Field(ge=0)
    prompt_duration: float = pa.Field(ge=0)
    output_duration: float = pa.Field(ge=0)
    total_duration: float = pa.Field(ge=0)
    prompt_tokens: int = pa.Field(ge=0)
    output_tokens: int = pa.Field(ge=0)
    prompt_tps: float = pa.Field(ge=0)
    output_tps: float = pa.Field(ge=0)
    output_token_latency: float = pa.Field(ge=0)
    prompt_tps_per_batch: float = pa.Field(ge=0)
    output_tps_per_batch: float = pa.Field(ge=0)
    prompt_duration_pstdev: float = pa.Field(ge=0)
    output_duration_pstdev: float = pa.Field(ge=0)
    prompt_duration_pvariance: float = pa.Field(ge=0)
    output_duration_pvariance: float = pa.Field(ge=0)


class FeaturesDataSchema(pa.DataFrameModel):
    """Schema for preprocessed benchmark data."""

    model_name: str = pa.Field()
    model_size_b: float = pa.Field(ge=0)
    model_bits_per_param: int = pa.Field(ge=0)
    context_length: int = pa.Field(ge=0)
    batch_size: int = pa.Field(ge=0)
    seq_length: int = pa.Field(ge=0)
    tokens_total: int = pa.Field(ge=0)


class TrainDataSchema(FeaturesDataSchema):
    """Schema for preprocessed benchmark data."""

    target: float = pa.Field(ge=0)


class SummaryDataSchema(pa.DataFrameModel):
    """Schema for summarized benchmark data."""

    model_name: str = pa.Field()
    avg_tps: float = pa.Field(ge=0)
    avg_latency: float = pa.Field(ge=0)
    avg_prompt_tps: float = pa.Field(ge=0)


class ScalingDataSchema(pa.DataFrameModel):
    """Schema for scaling analysis results DataFrame."""

    model_name: str = pa.Field()
    model_size_b: float = pa.Field(ge=0)
    tps_b1_s1024: float = pa.Field(ge=0)
    b_max_s1024: float = pa.Field(ge=0)
    b_max_s1024_tps: float = pa.Field(ge=0)
    b_max_s8192: float = pa.Field(ge=0)
    b_max_s8192_tps: float = pa.Field(ge=0)
    b_max_s65536: float = pa.Field(ge=0)
    b_max_s65536_tps: float = pa.Field(ge=0)
