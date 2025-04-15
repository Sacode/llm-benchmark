import logging

import pandas as pd

from .utils import parse_model_size

# Configure logging at module level
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess benchmark results DataFrame by adding calculated metrics.
    
    Args:
        df: Input DataFrame containing raw benchmark results. Must contain columns:
            - output_tokens: Number of output tokens generated
            - generation_duration: Time taken for generation (seconds)
            - total_duration: Total request duration (seconds)
            - prompt_tokens: Number of prompt tokens processed
            - prompt_duration: Time taken for prompt processing (seconds)
            - model: Model name/identifier string
            
    Returns:
        pd.DataFrame: Processed DataFrame with additional calculated columns:
            - TPS: Tokens per second for generation (output_tokens / generation_duration)
            - Latency: Total request duration (same as total_duration)
            - Prompt_TPS: Tokens per second for prompt processing
            - Total_TPS: Combined tokens per second for entire request
            - model_size_B: Model size in billions of parameters (parsed from model name)
            
    Raises:
        ValueError: If required columns are missing or contain invalid values

    """
    # Validate input columns
    required_cols = [
        'output_tokens', 'generation_duration', 'total_duration',
        'prompt_tokens', 'prompt_duration', 'model'
    ]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
        
    # Convert numeric columns to float for type safety
    numeric_cols = [
        'output_tokens', 'generation_duration', 'total_duration',
        'prompt_tokens', 'prompt_duration'
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='raise')
        
    # Calculate metrics with safety checks
    try:
        df['TPS'] = df['output_tokens'] / df['generation_duration']
        df['Latency'] = df['total_duration']
        df['Prompt_TPS'] = df['prompt_tokens'] / df['prompt_duration']
        df['Total_TPS'] = (df['prompt_tokens'] + df['output_tokens']) / df['total_duration']
        df['model_size_B'] = df['model'].apply(parse_model_size)
    except Exception as e:
        logger.error(f"Error calculating metrics: {e}")
        raise ValueError("Failed to calculate metrics") from e
        
    logger.info(f"Successfully preprocessed {len(df)} benchmark records")
    return df


def summarize_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate summary statistics grouped by model.
    
    Args:
        df: Input DataFrame containing preprocessed benchmark results. Must contain columns:
            - model: Model name/identifier
            - TPS: Tokens per second for generation
            - Latency: Total request duration
            - Prompt_TPS: Tokens per second for prompt processing
            - Total_TPS: Combined tokens per second
            - model_size_B: Model size in billions of parameters
            
    Returns:
        pd.DataFrame: Summary statistics DataFrame with columns:
            - model: Model name
            - avg_tps: Mean TPS
            - std_tps: Standard deviation of TPS
            - avg_latency: Mean latency
            - avg_prompt_tps: Mean prompt TPS
            - avg_total_tps: Mean total TPS
            - model_size_B: Model size
            
    Raises:
        ValueError: If input DataFrame is empty or missing required columns

    """
    if df.empty:
        raise ValueError("Input DataFrame is empty")
        
    required_cols = ['model', 'TPS', 'Latency', 'Prompt_TPS', 'Total_TPS', 'model_size_B']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    summary = df.groupby('model').agg(
        avg_tps=('TPS', 'mean'),
        std_tps=('TPS', 'std'),
        avg_latency=('Latency', 'mean'),
        avg_prompt_tps=('Prompt_TPS', 'mean'),
        avg_total_tps=('Total_TPS', 'mean'),
        model_size_B=('model_size_B', 'first')  # Assuming size is constant per model
    ).reset_index()
    
    logger.info("\n=== Benchmark Summary ===")
    logger.info("\n" + summary.to_string())
    return summary