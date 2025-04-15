# Imports from standard libraries and third-party packages
import warnings

import numpy as np
from scipy.optimize import minimize
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# Imports from local modules
from .models import (
    segmented_experimental_loss,
    segmented_experimental_model,
    segmented_llm_model,
    segmented_model_loss,
)
from .visualization import (
    visualize_log_linear_model,
    visualize_segmented_experimental_model,
    visualize_segmented_model,
)

# Suppress ConvergenceWarning for Ridge if alpha is small or iterations are limited
warnings.filterwarnings("ignore", category=ConvergenceWarning)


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

    if len(df_model) < 5:  # Need enough data for train/test split and complex models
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
            "coefficients": {name: float(coef) for name, coef in zip(feature_names, log_linear_model.coef_, strict=False)}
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
            "coefficients": {name: float(coef) for name, coef in zip(["P", "B"], log_linear_simple_model.coef_, strict=False)}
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
                opt_params, strict=False
            )}
        }

    except Exception as e:
        results["Segmented Physical Model"] = {"Error": str(e)}
        analysis_results["Segmented Physical Model"] = {"Error": str(e)}

    # --- 4. Segmented Experimental Model (B_max depends on P, N) ---
    try:
        # Reuse numpy arrays
        # X_train_np, X_test_np, y_train.values, y_test

        # Initial parameter guesses
        # [C, a, b, alpha, K_bmax, d, e, beta, threshold]
        mean_P = X_train_orig["model_size_B"].mean()
        mean_N = X_train_orig["context_length"].mean()
        max_B = X_train_orig["batch_size"].max()
        mean_TPS = y_train.mean()

        # Initial guesses for d and e
        initial_d = 0.5
        initial_e = 0.1
        # Guess K_bmax based on max_B and mean P, N with initial d, e
        initial_K_bmax = max_B * (mean_P**initial_d) * (mean_N**initial_e)

        initial_params_exp = [
            mean_TPS,       # C
            1.0,            # a
            0.1,            # b
            0.5,            # alpha
            initial_K_bmax,  # K_bmax
            initial_d,      # d
            initial_e,      # e
            0.5,            # beta (penalty_factor)
            mean_P * mean_N * max_B  # threshold
        ]

        # Parameter bounds
        bounds_exp = [
            (0.1, mean_TPS * 10),  # C
            (0.1, 2.0),            # a
            (0.01, 1.0),           # b
            (0.1, 1.0),            # alpha
            (1.0, initial_K_bmax * 10),  # K_bmax (positive, tighter range)
            (0.01, 1.0),           # d (positive, tighter range)
            (0.01, 1.0),           # e (positive)
            (0.0, 1.0),            # beta
            (1.0, X_train_orig["model_size_B"].max() *
             X_train_orig["context_length"].max() * max_B * 2)  # threshold
        ]

        # Optimize model parameters
        result_exp = minimize(
            segmented_experimental_loss,
            initial_params_exp,
            args=(X_train_np, y_train.values),
            bounds=bounds_exp,
            method='L-BFGS-B'
        )

        # Get optimized parameters
        opt_params_exp = result_exp.x

        # Predict on test set
        y_pred_exp = segmented_experimental_model(opt_params_exp, X_test_np)

        # Calculate metrics
        r2_exp = r2_score(y_test, y_pred_exp)
        mae_exp = mean_absolute_error(y_test, y_pred_exp)

        # Store results
        param_names_exp = ["C", "a", "b", "alpha",
                           "K_bmax", "d", "e", "beta", "threshold"]
        results["Segmented Experimental Model"] = {
            "R2": r2_exp,
            "MAE": mae_exp,
            "params": opt_params_exp,
            "param_names": param_names_exp
        }

        # Store in analysis_results
        analysis_results["Segmented Experimental Model"] = {
            "R2": float(r2_exp),
            "MAE": float(mae_exp),
            "parameters": {name: float(value) for name, value in zip(
                param_names_exp, opt_params_exp, strict=False
            )}
        }

    except Exception as e:
        results["Segmented Experimental Model"] = {"Error": str(e)}
        analysis_results["Segmented Experimental Model"] = {"Error": str(e)}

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
        if len(df_model) >= 5:
            visualize_log_linear_model(df_model, model, results["Log-Linear (Power Law)"]["feature_names"],
                                       results["Log-Linear (Power Law)"]["is_log"])
        feature_names = results["Log-Linear (Power Law)"]["feature_names"]
        is_log = results["Log-Linear (Power Law)"]["is_log"]

        print("\n  Log-Linear (Power Law) Model:")
        print(f"    Intercept: {np.expm1(model.intercept_):.4f}")
        print("    Coefficients (exponents in power law):")
        for name, coef in zip(feature_names, model.coef_, strict=False):
            print(f"      log({name}): {coef:.4f}")

        # Print the formula in a readable format
        formula = f"TPS ≈ {np.expm1(model.intercept_):.4f}"
        for name, coef in zip(feature_names, model.coef_, strict=False):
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
        for name, coef in zip(feature_names, model.coef_, strict=False):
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
            print("        and could potentially be removed from the model")

    # 2. Simplified Log-Linear model (without context length)
    if "Simplified Log-Linear (No Context)" in results and "Error" not in results["Simplified Log-Linear (No Context)"]:
        model = results["Simplified Log-Linear (No Context)"]["model"]
        feature_names = results["Simplified Log-Linear (No Context)"]["feature_names"]
        is_log = results["Simplified Log-Linear (No Context)"]["is_log"]

        print("\n  Simplified Log-Linear Model (without context length):")
        print(f"    Intercept: {np.expm1(model.intercept_):.4f}")
        print("    Coefficients (exponents in power law):")
        for name, coef in zip(feature_names, model.coef_, strict=False):
            print(f"      log({name}): {coef:.4f}")

        # Print the formula in a readable format
        formula = f"TPS ≈ {np.expm1(model.intercept_):.4f}"
        for name, coef in zip(feature_names, model.coef_, strict=False):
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
        for name, coef in zip(feature_names, model.coef_, strict=False):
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
        if len(df_model) >= 5:
            visualize_segmented_model(df_model, params, param_names)

        print("\n  Segmented Physical Model:")
        print("    Parameters:")
        for name, value in zip(param_names, params, strict=False):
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

    # 4. Segmented Experimental Model
    if "Segmented Experimental Model" in results and "Error" not in results["Segmented Experimental Model"]:
        params = results["Segmented Experimental Model"]["params"]
        param_names = results["Segmented Experimental Model"]["param_names"]

        # Visualize the segmented experimental model if we have enough data
        if len(df_model) >= 5:
            visualize_segmented_experimental_model(
                df_model, params, param_names)

        print("\n  Segmented Experimental Model (B_max depends on P, N):")
        print("    Parameters:")
        params_dict = {name: value for name, value in zip(
            param_names, params, strict=False)}
        for name, value in params_dict.items():
            print(f"      {name}: {value:.4f}")

        # Print the formula in a readable format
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
        print(f"    Formula: {formula}")

        # Add formula to analysis_results
        if "Segmented Experimental Model" in analysis_results:
            analysis_results["Segmented Experimental Model"]["formula"] = formula
        print("    Interpretation:")
        print(f"      - Base performance constant: {C:.4f}")
        print(f"      - TPS inversely proportional to P^{a:.4f} and N^{b:.4f}")
        print(f"      - Batch efficiency scales as B^{alpha:.4f}")
        print(f"      - Batch saturation point B_max ≈ {bmax_formula}")
        print(
            f"      - Memory/bandwidth limitations occur when P*N*B > {threshold:.1f}")

    return analysis_results