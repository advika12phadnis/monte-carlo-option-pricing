"""Run: pytest -q"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mcpricer import (bs_price, bs_delta, geometric_asian_call, price_european, price_asian,
                      price_barrier, price_american_lsm, greeks_european)

S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20


@pytest.mark.parametrize("option", ["call", "put"])
@pytest.mark.parametrize("kw", [{}, {"antithetic": True}, {"control_variate": True}])
def test_european_matches_black_scholes(option, kw):
    res = price_european(S0, K, T, r, sigma, option=option, n_paths=200_000, seed=0, **kw)
    assert abs(res.price - bs_price(S0, K, T, r, sigma, option=option)) < 4 * res.std_error


def test_put_call_parity():
    import numpy as np
    c = price_european(S0, K, T, r, sigma, option="call", n_paths=200_000, seed=1)
    p = price_european(S0, K, T, r, sigma, option="put", n_paths=200_000, seed=1)
    assert abs((c.price - p.price) - (S0 - K * np.exp(-r * T))) < 4 * c.std_error


def test_variance_reduction_lowers_se():
    plain = price_european(S0, K, T, r, sigma, seed=2)
    cv = price_european(S0, K, T, r, sigma, control_variate=True, seed=2)
    assert cv.std_error < plain.std_error


def test_asian_cheaper_than_european_and_cv_consistent():
    plain = price_asian(S0, K, T, r, sigma, n_steps=50, n_paths=100_000, seed=3)
    cv = price_asian(S0, K, T, r, sigma, n_steps=50, n_paths=100_000, control_variate=True, seed=3)
    assert plain.price < bs_price(S0, K, T, r, sigma)
    assert abs(plain.price - cv.price) < 4 * plain.std_error
    # arithmetic average >= geometric average
    assert cv.price >= geometric_asian_call(S0, K, T, r, sigma, 50) - 1e-6


def test_barrier_in_out_parity():
    kw = dict(n_steps=100, n_paths=100_000, seed=4)
    out = price_barrier(S0, K, T, r, sigma, 90, "down-and-out", **kw).price
    inn = price_barrier(S0, K, T, r, sigma, 90, "down-and-in", **kw).price
    vanilla = price_european(S0, K, T, r, sigma, n_paths=100_000, seed=4)
    assert abs((out + inn) - vanilla.price) < 0.1


def test_american_put_premium():
    # Longstaff-Schwartz (2001) benchmark: S=36, K=40, r=6%, sigma=20%, T=1 -> ~4.478
    am = price_american_lsm(36, 40, 1.0, 0.06, 0.20, option="put", n_steps=50,
                            n_paths=100_000, seed=5)
    assert abs(am.price - 4.478) < 0.03
    assert am.price > bs_price(36, 40, 1.0, 0.06, 0.20, option="put")


def test_delta():
    g = greeks_european(S0, K, T, r, sigma)
    assert abs(g["delta"] - bs_delta(S0, K, T, r, sigma)) < 0.01
