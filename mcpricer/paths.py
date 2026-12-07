"""Path simulation under risk-neutral Geometric Brownian Motion."""
import numpy as np


def simulate_gbm(S0, T, r, sigma, n_paths, n_steps, q=0.0, antithetic=False, seed=None):
    """Simulate GBM paths using the exact log-normal discretisation.

    dS = (r - q) S dt + sigma S dW

    Returns an array of shape (n_paths, n_steps + 1), column 0 = S0.
    With antithetic=True, half the paths use Z and half use -Z
    (n_paths is rounded up to an even number).
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps

    if antithetic:
        half = (n_paths + 1) // 2
        Z = rng.standard_normal((half, n_steps))
        Z = np.vstack([Z, -Z])
    else:
        Z = rng.standard_normal((n_paths, n_steps))

    increments = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    log_paths = np.cumsum(increments, axis=1)
    log_paths = np.hstack([np.zeros((Z.shape[0], 1)), log_paths])
    return S0 * np.exp(log_paths)
