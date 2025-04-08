import json
import os
import re
import warnings
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy.optimize import curve_fit, minimize
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.exceptions import ConvergenceWarning

# Suppress ConvergenceWarning for Ridge if alpha is small or iterations are limited
warnings.filterwarnings("ignore", category=ConvergenceWarning)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Try to find the latest results file (timestamped or not)
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DEFAULT_RESULTS_JSON = os.path.join(RESULTS_DIR, "benchmark_results.json")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "benchmark_summary.csv")
ANALYSIS_JSON = os.path.join(RESULTS_DIR, "analysis_results.json")
PLOT_TPS = os.path.join(RESULTS_DIR, "tps_vs_batch_size.png")
PLOT_LAT = os.path.join(RESULTS_DIR, "latency_vs_batch_size.png")
PLOT_TPS_MODEL = os.path.join(RESULTS_DIR, "tps_vs_model_size.png")
PLOT_LOG_LINEAR_FIT = os.path.join(RESULTS_DIR, "log_linear_fit.png")
PLOT_SEGMENTED_MODEL_FIT = os.path.join(RESULTS_DIR, "segmented_model_fit.png")
PLOT_LAT_MODEL = os.path.join(RESULTS_DIR, "latency_vs_model_size.png")


def find_latest_results_file():
    # Look for timestamped subdirs, pick the latest, else fallback to default
    subdirs = [d for d in os.listdir(RESULTS_DIR) if os.path.isdir(
        os.path.join(RESULTS_DIR, d))]
    timestamped = sorted(
        [d for d in subdirs if re.match(r"\d{8}_\d{6}", d)], reverse=True)
    if timestamped:
        candidate = os.path.join(
            RESULTS_DIR, timestamped[0], "benchmark_results.json")
        if os.path.exists(candidate):
            return candidate
    if os.path.exists(DEFAULT_RESULTS_JSON):
        return DEFAULT_RESULTS_JSON
    raise FileNotFoundError("No benchmark_results.json found in results/")


def parse_model_size(model_name):
    # Try to extract model size in B (billion) from model name, e.g. "Qwen2.5-0.5B-Instruct-GPTQ-Int4"
    match = re.search(r"(\d+(?:\.\d+)?)[Bb]", model_name)
    if match:
        return float(match.group(1))
    # Try to extract in M (million)
    match = re.search(r"(\d+(?:\.\d+)?)[Mm]", model_name)
    if match:
        return float(match.group(1)) / 1000
    return np.nan


# Segmented model with physically-based components
def segmented_llm_model(params, X):
    """
    Physically-based segmented model for LLM inference performance.

    Parameters:
    -----------
    params : array-like
        Model parameters [C, a, b, alpha, B_max, beta, threshold]
    X : array-like, shape (n_samples, 3)
        Input features [P, B, N]

    Returns:
    --------
    TPS : array-like
        Predicted tokens per second
    """
    C, a, b, alpha, B_max, beta, threshold = params
    P, B, N = X[:, 0], X[:, 1], X[:, 2]

    # Computational component (inverse of P^a * N^b)
    comp_factor = (P**a * N**b)**(-1)

    # Batch parallelism with saturation
    batch_factor = np.minimum(B**alpha, B_max**alpha)

    # Memory/bandwidth limitation factor
    mem_factor = 1.0 - beta * np.maximum(0, P*N*B - threshold) / threshold
    # Prevent negative or zero values
    mem_factor = np.maximum(0.01, mem_factor)

    # Combined model
    TPS = C * comp_factor * batch_factor * mem_factor

    return TPS


# Loss function for segmented model optimization
def segmented_model_loss(params, X, y):
    """Loss function for segmented model optimization."""
    y_pred = segmented_llm_model(params, X)
    # Use mean squared error as loss
    return np.mean((y - y_pred)**2)


def train_and_evaluate_models(df):
    """Trains and evaluates regression models to predict TPS."""
    print("\n=== Empirical Model Fitting (Predicting TPS) ===")
    analysis_results = {}

    # Prepare data: Use model size, batch size, context length to predict TPS
    # Drop rows where TPS or model_size_B is NaN or non-positive (for log transform)
    df_model = df.dropna(
        subset=["model_size_B", "batch_size", "context_length", "TPS"])
    # Ensure values are positive for log transforms and ratio calculations
    df_model = df_model[df_model["TPS"] > 1e-6]
    df_model = df_model[df_model["model_size_B"] > 1e-6]
    df_model = df_model[df_model["batch_size"] > 1e-6]
    df_model = df_model[df_model["context_length"] > 1e-6]

    if len(df_model) < 10:  # Need enough data for train/test split and complex models
        print(
            f"Insufficient data points ({len(df_model)}) to train regression models reliably.")
        return {}

    features_orig = ["model_size_B", "batch_size", "context_length"]
    feature_names = ["P", "B", "N"]  # Shorter names for display
    target = "TPS"

    X = df_model[features_orig].copy()
    y = df_model[target]

    # Split data
    X_train_orig, X_test_orig, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42)

    results = {}
    models = {}

    # --- 1. Log-Linear (Power Law) Regression ---
    # log(TPS) = log(a) + b*log(P) + c*log(B) + d*log(N)
    try:
        X_log_train = np.log1p(X_train_orig)
        X_log_test = np.log1p(X_test_orig)
        y_log_train = np.log1p(y_train)

        log_linear_model = LinearRegression()
        log_linear_model.fit(X_log_train, y_log_train)
        y_log_pred = log_linear_model.predict(X_log_test)
        y_pred = np.expm1(y_log_pred)
        y_pred[y_pred < 0] = 0  # Ensure non-negative

        results["Log-Linear (Power Law)"] = {
            "R2": r2_score(y_test, y_pred),
            "MAE": mean_absolute_error(y_test, y_pred),
            "model": log_linear_model,
            "feature_names": feature_names,
            "is_log": True
        }
        models["Log-Linear (Power Law)"] = log_linear_model

        # Store in analysis_results
        analysis_results["Log-Linear (Power Law)"] = {
            "R2": float(r2_score(y_test, y_pred)),
            "MAE": float(mean_absolute_error(y_test, y_pred)),
            "intercept": float(np.expm1(log_linear_model.intercept_)),
            "coefficients": {name: float(coef) for name, coef in zip(feature_names, log_linear_model.coef_)}
        }
    except Exception as e:
        results["Log-Linear (Power Law)"] = {"Error": str(e)}

    # --- 2. Simplified Log-Linear (Power Law) Regression without Context Length ---
    # log(TPS) = log(a) + b*log(P) + c*log(B)
    try:
        # Use only model_size_B and batch_size features
        X_simple_train = X_train_orig[["model_size_B", "batch_size"]].copy()
        X_simple_test = X_test_orig[["model_size_B", "batch_size"]].copy()

        # Log transform
        X_log_simple_train = np.log1p(X_simple_train)
        X_log_simple_test = np.log1p(X_simple_test)

        # Train model
        log_linear_simple_model = LinearRegression()
        log_linear_simple_model.fit(X_log_simple_train, y_log_train)

        # Predict
        y_log_pred_simple = log_linear_simple_model.predict(X_log_simple_test)
        y_pred_simple = np.expm1(y_log_pred_simple)
        y_pred_simple[y_pred_simple < 0] = 0  # Ensure non-negative

        # Store results
        results["Simplified Log-Linear (No Context)"] = {
            "R2": r2_score(y_test, y_pred_simple),
            "MAE": mean_absolute_error(y_test, y_pred_simple),
            "model": log_linear_simple_model,
            "feature_names": ["P", "B"],  # Only P and B
            "is_log": True
        }
        models["Simplified Log-Linear (No Context)"] = log_linear_simple_model

        # Store in analysis_results
        analysis_results["Simplified Log-Linear (No Context)"] = {
            "R2": float(r2_score(y_test, y_pred_simple)),
            "MAE": float(mean_absolute_error(y_test, y_pred_simple)),
            "intercept": float(np.expm1(log_linear_simple_model.intercept_)),
            "coefficients": {name: float(coef) for name, coef in zip(["P", "B"], log_linear_simple_model.coef_)}
        }
    except Exception as e:
        results["Simplified Log-Linear (No Context)"] = {"Error": str(e)}

    # --- 3. Segmented Model with Physically-Based Components ---
    try:
        # Convert to numpy arrays for optimization
        X_train_np = X_train_orig.values
        X_test_np = X_test_orig.values

        # Initial parameter guesses based on domain knowledge
        # [C, a, b, alpha, B_max, beta, threshold]
        # C: base performance constant
        # a: model size exponent (typically ~1)
        # b: context length exponent (typically <1)
        # alpha: batch efficiency exponent (typically <1)
        # B_max: batch size at which saturation occurs
        # beta: memory limitation factor
        # threshold: P*N*B threshold where memory limitations start

        # Get some statistics to help with initial guesses
        max_B = X_train_orig["batch_size"].max()
        mean_TPS = y_train.mean()

        initial_params = [
            mean_TPS,  # C: base constant around mean TPS
            1.0,       # a: model size exponent ~1
            0.1,       # b: context length exponent <1
            0.5,       # alpha: batch efficiency <1
            max_B,     # B_max: max batch size in training
            0.5,       # beta: memory limitation factor
            X_train_orig["model_size_B"].mean() *
            X_train_orig["context_length"].mean() * max_B  # threshold
        ]

        # Parameter bounds to ensure physically meaningful values
        bounds = [
            (0.1, mean_TPS * 10),  # C: positive, reasonable range
            (0.1, 2.0),            # a: positive, reasonable range
            (0.01, 1.0),           # b: small positive value
            (0.1, 1.0),            # alpha: between 0 and 1
            (1.0, max_B * 2),      # B_max: positive, reasonable range
            (0.0, 1.0),            # beta: between 0 and 1
            (1.0, X_train_orig["model_size_B"].max() *
             # threshold: positive
             X_train_orig["context_length"].max() * max_B * 2)
        ]

        # Optimize model parameters
        result = minimize(
            segmented_model_loss,
            initial_params,
            args=(X_train_np, y_train.values),
            bounds=bounds,
            method='L-BFGS-B'
        )

        # Get optimized parameters
        opt_params = result.x

        # Predict on test set
        y_pred = segmented_llm_model(opt_params, X_test_np)

        # Calculate metrics
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)

        # Store results
        results["Segmented Physical Model"] = {
            "R2": r2,
            "MAE": mae,
            "params": opt_params,
            "param_names": ["C", "a", "b", "alpha", "B_max", "beta", "threshold"]
        }

        # Store in analysis_results
        analysis_results["Segmented Physical Model"] = {
            "R2": float(r2),
            "MAE": float(mae),
            "parameters": {name: float(value) for name, value in zip(
                ["C", "a", "b", "alpha", "B_max", "beta", "threshold"],
                opt_params
            )}
        }

    except Exception as e:
        results["Segmented Physical Model"] = {"Error": str(e)}

    # Print results
    print("Model Performance Metrics:")
    # Sort results by R2 score (descending) for clarity
    sorted_results = sorted(
        results.items(), key=lambda item: item[1].get('R2', -np.inf), reverse=True)

    for name, metrics in sorted_results:
        if "Error" in metrics:
            print(f"  {name}: Failed - {metrics['Error']}")
        else:
            print(f"  {name}:")
            print(f"    R² Score: {metrics['R2']:.4f}")
            print(f"    MAE:      {metrics['MAE']:.4f}")

    # Print model coefficients
    print("\nModel Coefficients:")

    # 1. Log-Linear (Power Law) model
    if "Log-Linear (Power Law)" in results and "Error" not in results["Log-Linear (Power Law)"]:
        model = results["Log-Linear (Power Law)"]["model"]

        # Visualize the model if we have enough data
        if len(df_model) >= 10:
            visualize_log_linear_model(df_model, model, results["Log-Linear (Power Law)"]["feature_names"],
                                       results["Log-Linear (Power Law)"]["is_log"])
        feature_names = results["Log-Linear (Power Law)"]["feature_names"]
        is_log = results["Log-Linear (Power Law)"]["is_log"]

        print("\n  Log-Linear (Power Law) Model:")
        print(f"    Intercept: {np.expm1(model.intercept_):.4f}")
        print("    Coefficients (exponents in power law):")
        for name, coef in zip(feature_names, model.coef_):
            print(f"      log({name}): {coef:.4f}")

        # Print the formula in a readable format
        formula = f"TPS ≈ {np.expm1(model.intercept_):.4f}"
        for name, coef in zip(feature_names, model.coef_):
            if coef >= 0:
                formula += f" * {name}^{coef:.4f}"
            else:
                formula += f" / {name}^{abs(coef):.4f}"
        print(f"    Formula: {formula}")

        # Add formula to analysis_results
        if "Log-Linear (Power Law)" in analysis_results:
            analysis_results["Log-Linear (Power Law)"]["formula"] = formula

        # Add interpretation
        print("    Interpretation:")
        for name, coef in zip(feature_names, model.coef_):
            if coef > 0:
                print(
                    f"      - TPS increases with {name} (exponent: {coef:.4f})")
            elif coef < 0:
                print(
                    f"      - TPS decreases with {name} (exponent: {abs(coef):.4f})")
            else:
                print(f"      - {name} has negligible effect on TPS")

        # Add specific interpretation for context length if it's small
        if feature_names[2] == "N" and abs(model.coef_[2]) < 0.1:
            print(
                f"      - Context length (N) has minimal impact (exponent: {abs(model.coef_[2]):.4f})")
            print(f"        and could potentially be removed from the model")

    # 2. Simplified Log-Linear model (without context length)
    if "Simplified Log-Linear (No Context)" in results and "Error" not in results["Simplified Log-Linear (No Context)"]:
        model = results["Simplified Log-Linear (No Context)"]["model"]
        feature_names = results["Simplified Log-Linear (No Context)"]["feature_names"]
        is_log = results["Simplified Log-Linear (No Context)"]["is_log"]

        print("\n  Simplified Log-Linear Model (without context length):")
        print(f"    Intercept: {np.expm1(model.intercept_):.4f}")
        print("    Coefficients (exponents in power law):")
        for name, coef in zip(feature_names, model.coef_):
            print(f"      log({name}): {coef:.4f}")

        # Print the formula in a readable format
        formula = f"TPS ≈ {np.expm1(model.intercept_):.4f}"
        for name, coef in zip(feature_names, model.coef_):
            if coef >= 0:
                formula += f" * {name}^{coef:.4f}"
            else:
                formula += f" / {name}^{abs(coef):.4f}"
        print(f"    Formula: {formula}")

        # Add formula to analysis_results
        if "Simplified Log-Linear (No Context)" in analysis_results:
            analysis_results["Simplified Log-Linear (No Context)"]["formula"] = formula

        # Add interpretation
        print("    Interpretation:")
        for name, coef in zip(feature_names, model.coef_):
            if coef > 0:
                print(
                    f"      - TPS increases with {name} (exponent: {coef:.4f})")
            elif coef < 0:
                print(
                    f"      - TPS decreases with {name} (exponent: {abs(coef):.4f})")
            else:
                print(f"      - {name} has negligible effect on TPS")

        # Compare with full model
        if "Log-Linear (Power Law)" in results and "Error" not in results["Log-Linear (Power Law)"]:
            full_r2 = results["Log-Linear (Power Law)"]["R2"]
            simple_r2 = results["Simplified Log-Linear (No Context)"]["R2"]
            r2_diff = full_r2 - simple_r2

            if r2_diff > 0.05:
                print(
                    f"      - Removing context length reduces R² by {r2_diff:.4f}, suggesting it is important")
            else:
                print(
                    f"      - Removing context length only reduces R² by {r2_diff:.4f}, confirming it has minimal impact")

    # 3. Segmented Physical Model
    if "Segmented Physical Model" in results and "Error" not in results["Segmented Physical Model"]:
        params = results["Segmented Physical Model"]["params"]
        param_names = results["Segmented Physical Model"]["param_names"]

        # Visualize the segmented model if we have enough data
        if len(df_model) >= 10:
            visualize_segmented_model(df_model, params, param_names)

        print("\n  Segmented Physical Model:")
        print("    Parameters:")
        for name, value in zip(param_names, params):
            print(f"      {name}: {value:.4f}")

        # Print the formula in a readable format
        C, a, b, alpha, B_max, beta, threshold = params
        formula = (
            f"TPS ≈ {C:.4f} * "
            f"(P^{a:.4f} * N^{b:.4f})^(-1) * "
            f"min(B^{alpha:.4f}, {B_max:.1f}^{alpha:.4f}) * "
            f"(1 - {beta:.4f}*max(0, P*N*B - {threshold:.1f})/{threshold:.1f})"
        )
        print(f"    Formula: {formula}")

        # Add formula to analysis_results
        if "Segmented Physical Model" in analysis_results:
            analysis_results["Segmented Physical Model"]["formula"] = formula
        print("    Interpretation:")
        print(f"      - Base performance constant: {C:.4f}")
        print(
            f"      - TPS is inversely proportional to P^{a:.4f} and N^{b:.4f}")
        print(
            f"      - Batch efficiency scales as B^{alpha:.4f} until B = {B_max:.1f}")
        print(
            f"      - Memory/bandwidth limitations occur when P*N*B > {threshold:.1f}")

    return analysis_results


def visualize_log_linear_model(df, model, feature_names, is_log=True):
    """
    Visualize the Log-Linear (Power Law) model predictions vs actual data.

    Parameters:
    -----------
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
    y_actual = df.loc[X.index, "TPS"]

    # Make predictions
    if is_log:
        X_log = np.log1p(X)
        y_log_pred = model.predict(X_log)
        y_pred = np.expm1(y_log_pred)
    else:
        y_pred = model.predict(X)

    # Plot 1: Predicted vs Actual
    axes[0].scatter(y_actual, y_pred, alpha=0.6)
    max_val = max(y_actual.max(), y_pred.max()) * 1.1
    axes[0].plot([0, max_val], [0, max_val], 'r--')
    axes[0].set_xlabel('Actual TPS')
    axes[0].set_ylabel('Predicted TPS')
    axes[0].set_title('Log-Linear Model: Predicted vs Actual TPS')
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Residuals
    residuals = y_actual - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.6)
    axes[1].axhline(y=0, color='r', linestyle='--')
    axes[1].set_xlabel('Predicted TPS')
    axes[1].set_ylabel('Residuals')
    axes[1].set_title('Log-Linear Model: Residuals')
    axes[1].grid(True, alpha=0.3)

    # Add model formula as text
    formula = f"TPS ≈ {np.expm1(model.intercept_):.4f}"
    for name, coef in zip(feature_names, model.coef_):
        if coef >= 0:
            formula += f" * {name}^{coef:.4f}"
        else:
            formula += f" / {name}^{abs(coef):.4f}"

    plt.figtext(0.5, 0.01, f"Model: {formula}", ha='center', fontsize=12,
                bbox={"facecolor": "lightgray", "alpha": 0.5, "pad": 5})

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)
    plt.savefig(PLOT_LOG_LINEAR_FIT)
    plt.close()


def visualize_segmented_model(df, params, param_names):
    """
    Visualize the Segmented Physical Model predictions vs actual data.

    Parameters:
    -----------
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

    # Plot 1: Predicted vs Actual
    axes[0].scatter(y_actual, y_pred, alpha=0.6)
    max_val = max(y_actual.max(), y_pred.max()) * 1.1
    axes[0].plot([0, max_val], [0, max_val], 'r--')
    axes[0].set_xlabel('Actual TPS')
    axes[0].set_ylabel('Predicted TPS')
    axes[0].set_title('Segmented Physical Model: Predicted vs Actual TPS')
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Residuals
    residuals = y_actual - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.6)
    axes[1].axhline(y=0, color='r', linestyle='--')
    axes[1].set_xlabel('Predicted TPS')
    axes[1].set_ylabel('Residuals')
    axes[1].set_title('Segmented Physical Model: Residuals')
    axes[1].grid(True, alpha=0.3)

    # Add model formula as text
    C, a, b, alpha, B_max, beta, threshold = params
    formula = (
        f"TPS ≈ {C:.4f} * "
        f"(P^{a:.4f} * N^{b:.4f})^(-1) * "
        f"min(B^{alpha:.4f}, {B_max:.1f}^{alpha:.4f}) * "
        f"(1 - {beta:.4f}*max(0, P*N*B - {threshold:.1f})/{threshold:.1f})"
    )

    plt.figtext(0.5, 0.01, f"Model: {formula}", ha='center', fontsize=12,
                bbox={"facecolor": "lightgray", "alpha": 0.5, "pad": 5})

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)
    plt.savefig(PLOT_SEGMENTED_MODEL_FIT)
    plt.close()


def main():
    # Load benchmark results
    results_json = find_latest_results_file()
    print(f"Loading benchmark results from {results_json} ...")
    with open(results_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    # If the file is a dict with 'benchmark_results', use that
    if isinstance(data, dict) and "benchmark_results" in data:
        data = data["benchmark_results"]

    records = []
    for entry in data:
        try:
            settings = entry["benchmark_settings"]
            engine_args = entry.get("engine_args", {})
            model_name = engine_args.get("model", "unknown")
            model_size_B = parse_model_size(model_name)
            B = settings["batch_size"]
            N = settings["context_length"]
            prompt_len = settings["prompt_len"]
            # Use the "benchmark" phase for timing
            bench = entry.get("benchmark", None)
            if not bench:
                continue
            start_time = bench["first_token_time"]
            end_time = bench["end_time"]
        except Exception:
            continue

        N_actual = N - prompt_len
        # Times are in ns, convert to seconds
        T = (end_time - start_time) / 1e9
        TPS = (B * N_actual) / T if T > 0 else float("nan")
        latency_per_token = T / N_actual if N_actual > 0 else float("nan")

        # Optionally, estimate FLOPs if model_size_B is available
        FLOPs_total = None
        effective_flops = None
        if not np.isnan(model_size_B):
            # Assume 2 * params per token (simplified)
            FLOPs_total = model_size_B * 1e9 * N_actual * B
            effective_flops = FLOPs_total / T if T > 0 else float("nan")

        records.append({
            "model": model_name,
            "model_size_B": model_size_B,
            "batch_size": B,
            "context_length": N,
            "prompt_len": prompt_len,
            "N_actual": N_actual,
            "T_sec": T,
            "TPS": TPS,
            "Latency_per_token": latency_per_token,
            "FLOPs_total": FLOPs_total,
            "Effective_FLOPS": effective_flops,
        })

    df = pd.DataFrame(records)
    if df.empty:
        print("No valid benchmark records found.")
        return

    # Save summary table
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df.to_csv(SUMMARY_CSV, index=False)
    print(f"Benchmark summary saved to {SUMMARY_CSV}")

    # --- Plotting ---
    print("Generating plots...")
    # Plot TPS vs. batch size for each context length and model size
    plt.figure(figsize=(8, 6))
    sns.lineplot(
        data=df,
        x="batch_size",
        y="TPS",
        hue="context_length",
        style="model",
        markers=True,
        dashes=False,
        legend="full"
    )
    plt.title("Tokens per Second (TPS) vs. Batch Size")
    plt.xlabel("Batch Size")
    plt.ylabel("Tokens per Second (TPS)")
    plt.legend(title="Context Length / Model")
    plt.tight_layout()
    plt.savefig(PLOT_TPS)
    plt.close()

    # Plot Latency per Token vs. batch size
    plt.figure(figsize=(8, 6))
    sns.lineplot(
        data=df,
        x="batch_size",
        y="Latency_per_token",
        hue="context_length",
        style="model",
        markers=True,
        dashes=False,
        legend="full"
    )
    plt.title("Latency per Token vs. Batch Size")
    plt.xlabel("Batch Size")
    plt.ylabel("Latency per Token (s)")
    plt.legend(title="Context Length / Model")
    plt.tight_layout()
    plt.savefig(PLOT_LAT)
    plt.close()

    # Plot TPS vs. model size (for fixed batch size and context length, if possible)
    if df["model_size_B"].notnull().any():
        # Pick the most common batch size and context length for comparison
        try:
            mode_B = df["batch_size"].mode()[0]
            mode_N = df["context_length"].mode()[0]
            df_fixed = df[(df["batch_size"] == mode_B) &
                          (df["context_length"] == mode_N) &
                          # Sort for line plot
                          (df["model_size_B"].notnull())].sort_values("model_size_B")
            if not df_fixed.empty:
                plt.figure(figsize=(8, 6))
                sns.lineplot(
                    data=df_fixed,
                    x="model_size_B",
                    y="TPS",
                    marker="o"
                )
                plt.title(f"TPS vs. Model Size (B={mode_B}, N={mode_N})")
                plt.xlabel("Model Size (Billion Params)")
                plt.ylabel("Tokens per Second (TPS)")
                plt.tight_layout()
                plt.savefig(PLOT_TPS_MODEL)
                plt.close()

                plt.figure(figsize=(8, 6))
                sns.lineplot(
                    data=df_fixed,
                    x="model_size_B",
                    y="Latency_per_token",
                    marker="o"
                )
                plt.title(
                    f"Latency per Token vs. Model Size (B={mode_B}, N={mode_N})")
                plt.xlabel("Model Size (Billion Params)")
                plt.ylabel("Latency per Token (s)")
                plt.tight_layout()
                plt.savefig(PLOT_LAT_MODEL)
                plt.close()
        except IndexError:
            print(
                "Could not determine mode for batch size or context length for model size plots.")
        except Exception as e:
            print(f"Error generating model size plots: {e}")

    print(f"Plots saved to {RESULTS_DIR}")

    # --- Empirical Model Fitting ---
    analysis_results = train_and_evaluate_models(df)

    # --- Simple Power Law Fit (Optional, kept for reference) ---
    if df["model_size_B"].notnull().any():
        df_reg = df[df["TPS"] > 0].dropna(subset=["model_size_B", "TPS"])
        if len(df_reg) >= 2:
            def power_law(x, a, b):
                # Ensure x is positive for power law
                return a * np.power(np.maximum(x, 1e-9), b)

            try:
                # Provide initial guess, increase maxfev
                p0 = [max(df_reg["TPS"]), -1.0]  # Initial guess
                popt, _ = curve_fit(
                    power_law, df_reg["model_size_B"], df_reg["TPS"], p0=p0, maxfev=20000)
                a, b = popt
                print(
                    f"\nSimple Power Law Fit (TPS vs. Model Size only): TPS ≈ {a:.3g} * (model_size_B)^{b:.3g}")

                # Add to analysis_results
                if analysis_results is None:
                    analysis_results = {}
                analysis_results["Simple Power Law"] = {
                    "a": float(a),
                    "b": float(b),
                    "formula": f"TPS ≈ {a:.3g} * (model_size_B)^{b:.3g}"
                }
            except RuntimeError:
                print(
                    "\nSimple Power Law Fit (TPS vs. Model Size only): Could not converge.")
            except Exception as e:
                print(
                    f"\nSimple Power Law Fit (TPS vs. Model Size only): Error - {e}")

    # --- Final Summary ---
    print("\n=== Benchmark Analysis Summary ===")
    print(f"Models tested: {df['model'].unique()}")
    print(f"Batch sizes: {sorted(df['batch_size'].unique())}")
    print(f"Context lengths: {sorted(df['context_length'].unique())}")
    print(f"See {SUMMARY_CSV} for full table and {RESULTS_DIR} for plots.")

    # --- Save Analysis Results to JSON ---
    if analysis_results and isinstance(analysis_results, dict):
        # Add summary statistics to analysis results
        analysis_results["summary"] = {
            "models_tested": [str(model) for model in df['model'].unique()],
            "batch_sizes": [float(size) for size in sorted(df['batch_size'].unique())],
            "context_lengths": [int(length) for length in sorted(df['context_length'].unique())],
            "total_benchmarks": len(df)
        }

        # Save to JSON file
        with open(ANALYSIS_JSON, "w", encoding="utf-8") as f:
            json.dump(analysis_results, f, indent=2)
        print(f"Analysis results saved to {ANALYSIS_JSON}")


if __name__ == "__main__":
    main()
