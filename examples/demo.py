"""Run: python examples/demo.py
Prints a pricing report and saves a convergence chart to examples/convergence.png."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mcpricer import (bs_price, bs_delta, bs_gamma, bs_vega, price_european, price_asian,
                      price_barrier, price_american_lsm, greeks_european)

S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
N = 100_000


def section(title):
    print(f"\n{title}\n" + "-" * len(title))


section("1. European call vs Black-Scholes")
bs = bs_price(S0, K, T, r, sigma)
print(f"Black-Scholes            : {bs:.4f}")
for label, kw in [("Plain MC", {}),
                  ("Antithetic", {"antithetic": True}),
                  ("Control variate", {"control_variate": True}),
                  ]:
    res = price_european(S0, K, T, r, sigma, n_paths=N, seed=1, **kw)
    print(f"{label:<25}: {res.price:.4f}  (se {res.std_error:.4f}, error {res.price - bs:+.4f})")

section("2. Greeks (MC finite differences vs closed form)")
g = greeks_european(S0, K, T, r, sigma)
print(f"Delta: MC {g['delta']:.4f} | BS {bs_delta(S0, K, T, r, sigma):.4f}")
print(f"Gamma: MC {g['gamma']:.4f} | BS {bs_gamma(S0, K, T, r, sigma):.4f}")
print(f"Vega : MC {g['vega']:.4f} | BS {bs_vega(S0, K, T, r, sigma):.4f}")

section("3. Arithmetic Asian call (252 monitoring dates)")
plain = price_asian(S0, K, T, r, sigma, n_paths=N, seed=2)
cv = price_asian(S0, K, T, r, sigma, n_paths=N, control_variate=True, seed=2)
print(f"Plain MC        : {plain}")
print(f"Geometric CV    : {cv}")
print(f"Variance reduction factor: {(plain.std_error / cv.std_error) ** 2:.0f}x")

section("4. Barrier options (barrier = 90 down / 120 up)")
for bt, B in [("down-and-out", 90), ("down-and-in", 90), ("up-and-out", 120), ("up-and-in", 120)]:
    print(f"{bt:<13}: {price_barrier(S0, K, T, r, sigma, B, bt, n_paths=N, seed=3)}")
print("(in + out should equal the vanilla call ~", f"{bs:.4f})")

section("5. American put via Longstaff-Schwartz")
am = price_american_lsm(S0, K, T, r, sigma, option="put", n_paths=N, seed=4)
eu = bs_price(S0, K, T, r, sigma, option="put")
print(f"American put (LSM)  : {am}")
print(f"European put (BS)   : {eu:.4f}")
print(f"Early-exercise premium: {am.price - eu:.4f}")

# ---- Convergence chart
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns = np.logspace(2, 5.5, 15).astype(int)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, kw, color in [("Plain MC", {}, "#8a8a8a"),
                             ("Control variate", {"control_variate": True}, "#2563eb")]:
        res = [price_european(S0, K, T, r, sigma, n_paths=n, seed=7, **kw) for n in ns]
        p = np.array([x.price for x in res])
        se = np.array([x.std_error for x in res])
        ax.plot(ns, p, marker="o", ms=3, color=color, label=label)
        ax.fill_between(ns, p - 1.96 * se, p + 1.96 * se, color=color, alpha=0.15)
    ax.axhline(bs, color="black", ls="--", lw=1, label=f"Black-Scholes ({bs:.3f})")
    ax.set_xscale("log")
    ax.set_xlabel("Number of paths")
    ax.set_ylabel("Call price")
    ax.set_title("Monte Carlo convergence with 95% confidence bands")
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "convergence.png")
    fig.savefig(out, dpi=150)
    print(f"\nSaved convergence chart -> {out}")
except ImportError:
    print("\n(install matplotlib to generate the convergence chart)")
