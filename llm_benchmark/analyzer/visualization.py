# llm_benchmark/analyzer/visualization.py
from itertools import cycle

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .constants import (
    PLOT_LOG_LINEAR_FIT,
    PLOT_SEGMENTED_EXP_MODEL_FIT,
    PLOT_SEGMENTED_MODEL_FIT,
)

# Assuming these models are defined in .models
# If they are still in analyze_benchmark.py, this import needs adjustment
# For now, importing them as if they are in .models as requested
from .models import segmented_experimental_model, segmented_llm_model


def visualize_log_linear_model(df, model, feature_names, is_log=True):
    """
    Visualize the Log-Linear (Power Law) model predictions vs actual data.

    Parameters
    ----------
    df : pandas.DataFrame
        The dataframe containing the benchmark data
    model : sklearn.linear_model
        The trained log-linear model
    feature_names : list
        List of feature names used in the model
    is_log : bool
        Whether the model was trained on log-transformed data

    """
    # Create a figure with 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Prepare data for prediction
    X = df[["model_size_B", "batch_size", "context_length"]].copy()
    X = X.dropna()
    y_actual = df.loc[X.index, "TPS"].values  # Convert to numpy array
    model_details = df.loc[X.index, ['model', 'batch_size', 'context_length']]

    # Make predictions
    if is_log:
        X_log = np.log1p(X)
        y_log_pred = model.predict(X_log)
        y_pred = np.expm1(y_log_pred)
    else:
        y_pred = model.predict(X)
    y_pred[y_pred < 0] = 0  # Ensure non-negative predictions

    residuals = y_actual - y_pred

    # Combine data for easier plotting
    plot_df = model_details.copy()
    plot_df['y_actual'] = y_actual
    plot_df['y_pred'] = y_pred
    plot_df['residuals'] = residuals

    # Group data by unique combinations
    grouped = plot_df.groupby(['model', 'batch_size', 'context_length'])

    # Create distinct colors and markers
    unique_groups = plot_df[['model', 'batch_size',
                             'context_length']].drop_duplicates().values.tolist()
    n_groups = len(unique_groups)
    palette = sns.color_palette("husl", n_groups)
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h', '+', 'x']
    marker_cycler = cycle(markers)

    # Clear existing axes content if any (e.g., from previous legend)
    axes[0].clear()
    axes[1].clear()

    # Plotting loop for each unique combination
    for i, (name, group) in enumerate(grouped):
        model_name, batch_size, context_length = name
        label = f"{model_name} (B={batch_size}, N={context_length})"
        color = palette[i % len(palette)]
        marker = next(marker_cycler)

        # Plot Predicted vs Actual
        axes[0].scatter(group['y_actual'], group['y_pred'],
                        alpha=0.7, color=color, marker=marker, label=label)

        # Plot Residuals
        axes[1].scatter(group['y_pred'], group['residuals'],
                        alpha=0.7, color=color, marker=marker, label=label)

    # --- Add common elements back to Plot 1 ---
    max_val_actual = y_actual.max() if len(y_actual) > 0 else 1
    max_val_pred = y_pred.max() if len(y_pred) > 0 else 1
    max_val = max(max_val_actual, max_val_pred) * 1.1
    axes[0].plot([0, max_val], [0, max_val], 'r--',
                 label='_nolegend_')  # Identity line
    axes[0].set_xlabel('Actual TPS')
    axes[0].set_ylabel('Predicted TPS')
    axes[0].set_title('Log-Linear Model: Predicted vs Actual TPS')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(left=0)
    axes[0].set_ylim(bottom=0)

    # --- Add common elements back to Plot 2 ---
    axes[1].axhline(y=0, color='r', linestyle='--',
                    label='_nolegend_')  # Zero residual line
    axes[1].set_xlabel('Predicted TPS')
    axes[1].set_ylabel('Residuals (Actual - Predicted)')
    axes[1].set_title('Log-Linear Model: Residuals')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(left=0)

    # Add legend to the first subplot, positioned outside
    axes[0].legend(title="Model (B=Batch Size, N=Context Length)",
                   # Position slightly outside top-right
                   bbox_to_anchor=(1.02, 1),
                   loc='upper left',
                   fontsize='x-small',  # Smaller font for potentially long legend
                   ncol=1)  # Single column legend

    # Add model formula as text
    formula = f"TPS ≈ {np.expm1(model.intercept_):.4f}"
    for name, coef in zip(feature_names, model.coef_, strict=False):
        if coef >= 0:
            formula += f" * {name}^{coef:.4f}"
        else:
            formula += f" / {name}^{abs(coef):.4f}"

    plt.figtext(0.45, 0.01, f"Model: {formula}", ha='center', fontsize=9, wrap=True,
                bbox={"facecolor": "lightgray", "alpha": 0.5, "pad": 3})

    # Adjust layout to prevent legend overlap and make space for formula
    # Leave space on right and bottom
    plt.tight_layout(rect=[0, 0.05, 0.80, 0.95])
    plt.savefig(PLOT_LOG_LINEAR_FIT)
    plt.close()


def visualize_segmented_model(df, params, param_names):
    """
    Visualize the Segmented Physical Model predictions vs actual data.

    Parameters
    ----------
    df : pandas.DataFrame
        The dataframe containing the benchmark data
    params : array-like
        The parameters of the segmented model [C, a, b, alpha, B_max, beta, threshold]
    param_names : list
        List of parameter names

    """
    # Create a figure with 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Prepare data for prediction
    df_model = df.dropna(
        subset=["model_size_B", "batch_size", "context_length", "TPS"])
    X = df_model[["model_size_B", "batch_size", "context_length"]].values
    y_actual = df_model["TPS"].values

    # Make predictions
    y_pred = segmented_llm_model(params, X)
    y_pred[y_pred < 0] = 0  # Ensure non-negative predictions

    residuals = y_actual - y_pred

    # Combine data for easier plotting
    plot_df = df_model[['model', 'batch_size', 'context_length']].copy()
    plot_df['y_actual'] = y_actual
    plot_df['y_pred'] = y_pred
    plot_df['residuals'] = residuals

    # Group data by unique combinations
    grouped = plot_df.groupby(['model', 'batch_size', 'context_length'])

    # Create distinct colors and markers
    unique_groups = plot_df[['model', 'batch_size',
                             'context_length']].drop_duplicates().values.tolist()
    n_groups = len(unique_groups)
    palette = sns.color_palette("husl", n_groups)
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h', '+', 'x']
    marker_cycler = cycle(markers)

    # Clear existing axes content if any
    axes[0].clear()
    axes[1].clear()

    # Plotting loop for each unique combination
    for i, (name, group) in enumerate(grouped):
        model_name, batch_size, context_length = name
        label = f"{model_name} (B={batch_size}, N={context_length})"
        color = palette[i % len(palette)]
        marker = next(marker_cycler)

        # Plot Predicted vs Actual
        axes[0].scatter(group['y_actual'], group['y_pred'],
                        alpha=0.7, color=color, marker=marker, label=label)

        # Plot Residuals
        axes[1].scatter(group['y_pred'], group['residuals'],
                        alpha=0.7, color=color, marker=marker, label=label)

    # --- Add common elements back to Plot 1 ---
    max_val_actual = y_actual.max() if len(y_actual) > 0 else 1
    max_val_pred = y_pred.max() if len(y_pred) > 0 else 1
    max_val = max(max_val_actual, max_val_pred) * 1.1
    axes[0].plot([0, max_val], [0, max_val], 'r--',
                 label='_nolegend_')  # Identity line
    axes[0].set_xlabel('Actual TPS')
    axes[0].set_ylabel('Predicted TPS')
    axes[0].set_title('Segmented Physical Model: Predicted vs Actual TPS')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(left=0)
    axes[0].set_ylim(bottom=0)

    # --- Add common elements back to Plot 2 ---
    axes[1].axhline(y=0, color='r', linestyle='--',
                    label='_nolegend_')  # Zero residual line
    axes[1].set_xlabel('Predicted TPS')
    axes[1].set_ylabel('Residuals (Actual - Predicted)')
    axes[1].set_title('Segmented Physical Model: Residuals')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(left=0)

    # Add legend to the first subplot, positioned outside
    axes[0].legend(title="Model (B=Batch Size, N=Context Length)",
                   # Position slightly outside top-right
                   bbox_to_anchor=(1.02, 1),
                   loc='upper left',
                   fontsize='x-small',  # Smaller font for potentially long legend
                   ncol=1)  # Single column legend

    # Add model formula as text
    C, a, b, alpha, B_max, beta, threshold = params
    formula = (
        f"TPS ≈ {C:.4f} * "
        f"(P^{a:.4f} * N^{b:.4f})^(-1) * "
        f"min(B^{alpha:.4f}, {B_max:.1f}^{alpha:.4f}) * "
        f"(1 - {beta:.4f}*max(0, P*N*B - {threshold:.1f})/{threshold:.1f})"
    )

    plt.figtext(0.45, 0.01, f"Model: {formula}", ha='center', fontsize=9, wrap=True,
                bbox={"facecolor": "lightgray", "alpha": 0.5, "pad": 3})

    # Adjust layout to prevent legend overlap and make space for formula
    # Leave space on right and bottom
    plt.tight_layout(rect=[0, 0.05, 0.80, 0.95])
    plt.savefig(PLOT_SEGMENTED_MODEL_FIT)
    plt.close()


def visualize_segmented_experimental_model(df, params, param_names):
    """
    Visualize the Segmented Experimental Model predictions vs actual data.

    Parameters
    ----------
    df : pandas.DataFrame
        The dataframe containing the benchmark data
    params : array-like
        The parameters of the segmented experimental model [C, a, b, alpha, K_bmax, d, e, beta, threshold]
    param_names : list
        List of parameter names

    """
    # Create a figure with 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Prepare data for prediction
    df_model = df.dropna(
        subset=["model_size_B", "batch_size", "context_length", "TPS"])
    X = df_model[["model_size_B", "batch_size", "context_length"]].values
    y_actual = df_model["TPS"].values

    # Make predictions
    y_pred = segmented_experimental_model(params, X)
    y_pred[y_pred < 0] = 0  # Ensure non-negative predictions

    residuals = y_actual - y_pred

    # Combine data for easier plotting
    plot_df = df_model[['model', 'batch_size', 'context_length']].copy()
    plot_df['y_actual'] = y_actual
    plot_df['y_pred'] = y_pred
    plot_df['residuals'] = residuals

    # Group data by unique combinations
    grouped = plot_df.groupby(['model', 'batch_size', 'context_length'])

    # Create distinct colors and markers
    unique_groups = plot_df[['model', 'batch_size',
                             'context_length']].drop_duplicates().values.tolist()
    n_groups = len(unique_groups)
    palette = sns.color_palette("husl", n_groups)
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h', '+', 'x']
    marker_cycler = cycle(markers)

    # Clear existing axes content if any
    axes[0].clear()
    axes[1].clear()

    # Plotting loop for each unique combination
    for i, (name, group) in enumerate(grouped):
        model_name, batch_size, context_length = name
        label = f"{model_name} (B={batch_size}, N={context_length})"
        color = palette[i % len(palette)]
        marker = next(marker_cycler)

        # Plot Predicted vs Actual
        axes[0].scatter(group['y_actual'], group['y_pred'],
                        alpha=0.7, color=color, marker=marker, label=label)

        # Plot Residuals
        axes[1].scatter(group['y_pred'], group['residuals'],
                        alpha=0.7, color=color, marker=marker, label=label)

    # --- Add common elements back to Plot 1 ---
    max_val_actual = y_actual.max() if len(y_actual) > 0 else 1
    max_val_pred = y_pred.max() if len(y_pred) > 0 else 1
    max_val = max(max_val_actual, max_val_pred) * 1.1
    axes[0].plot([0, max_val], [0, max_val], 'r--',
                 label='_nolegend_')  # Identity line
    axes[0].set_xlabel('Actual TPS')
    axes[0].set_ylabel('Predicted TPS')
    axes[0].set_title('Segmented Experimental Model: Predicted vs Actual TPS')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(left=0)
    axes[0].set_ylim(bottom=0)

    # --- Add common elements back to Plot 2 ---
    axes[1].axhline(y=0, color='r', linestyle='--',
                    label='_nolegend_')  # Zero residual line
    axes[1].set_xlabel('Predicted TPS')
    axes[1].set_ylabel('Residuals (Actual - Predicted)')
    axes[1].set_title('Segmented Experimental Model: Residuals')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(left=0)

    # Add legend to the first subplot, positioned outside
    axes[0].legend(title="Model (B=Batch Size, N=Context Length)",
                   # Position slightly outside top-right
                   bbox_to_anchor=(1.02, 1),
                   loc='upper left',
                   fontsize='x-small',  # Smaller font for potentially long legend
                   ncol=1)  # Single column legend

    # Add model formula as text
    params_dict = {name: value for name, value in zip(
        param_names, params, strict=False)}
    C = params_dict["C"]
    a = params_dict["a"]
    b = params_dict["b"]
    alpha = params_dict["alpha"]
    K_bmax = params_dict["K_bmax"]
    d = params_dict["d"]
    e = params_dict["e"]
    beta = params_dict["beta"]
    threshold = params_dict["threshold"]

    bmax_formula = f"{K_bmax:.4f} / (P^{d:.4f} * N^{e:.4f})"
    formula = (
        f"TPS ≈ {C:.4f} * "
        f"(P^{a:.4f} * N^{b:.4f})^(-1) * "
        f"min(B^{alpha:.4f}, ({bmax_formula})^{alpha:.4f}) * "
        f"(1 - {beta:.4f}*max(0, P*N*B - {threshold:.1f})/{threshold:.1f})"
    )

    plt.figtext(0.45, 0.01, f"Model: {formula}", ha='center', fontsize=9, wrap=True,
                bbox={"facecolor": "lightgray", "alpha": 0.5, "pad": 3})

    # Adjust layout to prevent legend overlap and make space for formula
    # Leave space on right and bottom
    plt.tight_layout(rect=[0, 0.05, 0.80, 0.95])
    plt.savefig(PLOT_SEGMENTED_EXP_MODEL_FIT)
    plt.close()