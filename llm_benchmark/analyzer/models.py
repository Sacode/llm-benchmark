import numpy as np


# Segmented model with physically-based components
def segmented_llm_model(params, X):
    """
    Physically-based segmented model for LLM inference performance.

    Parameters
    ----------
    params : array-like
        Model parameters [C, a, b, alpha, B_max, beta, threshold]
    X : array-like, shape (n_samples, 3)
        Input features [P, B, N]

    Returns
    -------
    TPS : array-like
        Predicted tokens per second

    """
    C, a, b, alpha, B_max, penalty_factor, threshold = params
    P, B, N = X[:, 0], X[:, 1], X[:, 2]

    # Ensure P and N are positive for power calculation
    P_safe = np.maximum(P, 1e-9)
    N_safe = np.maximum(N, 1e-9)

    # Computational component (inverse of P^a * N^b)
    comp_factor = (P_safe**a * N_safe**b)**(-1)

    # Batch parallelism with saturation
    batch_factor = np.minimum(B**alpha, B_max**alpha)

    # represents the relative amount by which the load exceeds the threshold
    overload_factor = np.maximum(0, P*N*B - threshold) / threshold

    # Memory/bandwidth limitation factor
    mem_factor = 1.0 - penalty_factor * overload_factor

    # Alternative Quadratic form
    # mem_factor = 1.0 - (penalty_factor * overload_factor + penalty_factor2 * overload_factor^2)

    # Prevent negative or zero values
    mem_factor = np.maximum(0.01, mem_factor)

    # Combined model
    TPS = C * comp_factor * batch_factor * mem_factor

    return TPS


# Segmented experimental model with B_max dependent on P and N
def segmented_experimental_model(params, X):
    """
    Experimental segmented model where B_max depends on P and N.

    Parameters
    ----------
    params : array-like
        Model parameters [C, a, b, alpha, K_bmax, d, e, beta, threshold]
        - K_bmax, d, e define B_max(P,N) = K_bmax / (P^d * N^e)
    X : array-like, shape (n_samples, 3)
        Input features [P, B, N]

    Returns
    -------
    TPS : array-like
        Predicted tokens per second

    """
    C, a, b, alpha, K_bmax, d, e, penalty_factor, threshold = params
    P, B, N = X[:, 0], X[:, 1], X[:, 2]

    # Computational component
    comp_factor = (P**a * N**b)**(-1)

    # Calculate B_max dependent on P and N
    B_max_val = K_bmax / (P**d * N**e)
    # Ensure B_max_val is at least 1
    B_max_val = np.maximum(B_max_val, 1.0)

    # Batch parallelism with saturation dependent on P and N
    batch_factor = np.minimum(B**alpha, B_max_val**alpha)

    # Overload factor
    overload_factor = np.maximum(0, P*N*B - threshold) / threshold

    # Memory/bandwidth limitation factor
    mem_factor = 1.0 - penalty_factor * overload_factor
    mem_factor = np.maximum(0.01, mem_factor)  # Prevent negative TPS

    # Combined model
    TPS = C * comp_factor * batch_factor * mem_factor

    return TPS


# Loss function for segmented model optimization
def segmented_model_loss(params, X, y):
    """Loss function for segmented model optimization."""
    y_pred = segmented_llm_model(params, X)
    # Use mean squared error as loss
    return np.mean((y - y_pred)**2)


# Loss function for segmented experimental model optimization
def segmented_experimental_loss(params, X, y):
    """Loss function for segmented experimental model optimization."""
    y_pred = segmented_experimental_model(params, X)
    # Use mean squared error as loss
    return np.mean((y - y_pred)**2)