"""Closed-form Black-Scholes prices and Greeks — used as benchmarks for the Monte Carlo engine."""
import numpy as np
from scipy.stats import norm


def _d1_d2(S, K, T, r, sigma, q=0.0):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def bs_price(S, K, T, r, sigma, q=0.0, option="call"):
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if option == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    if option == "put":
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    raise ValueError("option must be 'call' or 'put'")


def bs_delta(S, K, T, r, sigma, q=0.0, option="call"):
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    return np.exp(-q * T) * (norm.cdf(d1) if option == "call" else norm.cdf(d1) - 1)


def bs_gamma(S, K, T, r, sigma, q=0.0):
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    return np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))


def bs_vega(S, K, T, r, sigma, q=0.0):
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def geometric_asian_call(S, K, T, r, sigma, n_steps, q=0.0):
    """Closed-form price of a discretely monitored geometric-average Asian call.
    Used as the control variate for arithmetic Asians."""
    n = n_steps
    sig_g = sigma * np.sqrt((n + 1) * (2 * n + 1) / (6 * n**2))
    mu_g = 0.5 * (r - q - 0.5 * sigma**2) * (n + 1) / n + 0.5 * sig_g**2
    d1 = (np.log(S / K) + (mu_g + 0.5 * sig_g**2) * T) / (sig_g * np.sqrt(T))
    d2 = d1 - sig_g * np.sqrt(T)
    return np.exp(-r * T) * (S * np.exp(mu_g * T) * norm.cdf(d1) - K * norm.cdf(d2))
