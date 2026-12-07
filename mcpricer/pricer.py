"""Monte Carlo pricers: European, Asian, barrier, American (Longstaff-Schwartz), plus Greeks."""
from dataclasses import dataclass

import numpy as np

from .black_scholes import geometric_asian_call
from .paths import simulate_gbm


@dataclass
class MCResult:
    price: float
    std_error: float
    n_paths: int

    @property
    def ci95(self):
        return (self.price - 1.96 * self.std_error, self.price + 1.96 * self.std_error)

    def __repr__(self):
        lo, hi = self.ci95
        return f"MCResult(price={self.price:.4f}, se={self.std_error:.4f}, 95% CI=[{lo:.4f}, {hi:.4f}])"


def _vanilla(ST, K, option):
    if option == "call":
        return np.maximum(ST - K, 0.0)
    if option == "put":
        return np.maximum(K - ST, 0.0)
    raise ValueError("option must be 'call' or 'put'")


def _summarise(discounted, antithetic):
    """Mean and standard error. For antithetic draws, pair-average first so the
    SE reflects the correlation between Z and -Z (otherwise SE is overstated)."""
    if antithetic:
        half = len(discounted) // 2
        discounted = 0.5 * (discounted[:half] + discounted[half:])
    n = len(discounted)
    return MCResult(discounted.mean(), discounted.std(ddof=1) / np.sqrt(n), n)


# ---------------------------------------------------------------- European
def price_european(S0, K, T, r, sigma, q=0.0, option="call",
                   n_paths=100_000, antithetic=False, control_variate=False, seed=None):
    """European option. Only the terminal price matters, so one step is exact.

    control_variate=True uses the discounted terminal stock price, whose
    risk-neutral expectation is S0*exp(-qT), as a control.
    """
    paths = simulate_gbm(S0, T, r, sigma, n_paths, 1, q, antithetic, seed)
    ST = paths[:, -1]
    disc = np.exp(-r * T)
    Y = disc * _vanilla(ST, K, option)

    if control_variate:
        X = disc * ST
        EX = S0 * np.exp(-q * T)
        b = np.cov(Y, X)[0, 1] / X.var(ddof=1)
        Y = Y - b * (X - EX)

    return _summarise(Y, antithetic)


# ---------------------------------------------------------------- Asian
def price_asian(S0, K, T, r, sigma, q=0.0, option="call", n_steps=252,
                n_paths=100_000, antithetic=False, control_variate=False, seed=None):
    """Arithmetic-average (fixed strike) Asian option, discretely monitored.

    control_variate=True (calls only) uses the geometric Asian, which has a
    closed form — the classic Kemna-Vorst trick, usually a huge variance cut.
    """
    paths = simulate_gbm(S0, T, r, sigma, n_paths, n_steps, q, antithetic, seed)
    monitored = paths[:, 1:]
    A = monitored.mean(axis=1)
    disc = np.exp(-r * T)
    Y = disc * _vanilla(A, K, option)

    if control_variate:
        if option != "call":
            raise NotImplementedError("Geometric control variate implemented for calls only")
        G = np.exp(np.log(monitored).mean(axis=1))
        X = disc * np.maximum(G - K, 0.0)
        EX = geometric_asian_call(S0, K, T, r, sigma, n_steps, q)
        b = np.cov(Y, X)[0, 1] / X.var(ddof=1)
        Y = Y - b * (X - EX)

    return _summarise(Y, antithetic)


# ---------------------------------------------------------------- Barrier
def price_barrier(S0, K, T, r, sigma, barrier, barrier_type="down-and-out", q=0.0,
                  option="call", n_steps=252, n_paths=100_000, antithetic=False, seed=None):
    """Discretely monitored knock-in / knock-out barrier option.

    barrier_type: 'up-and-out', 'down-and-out', 'up-and-in', 'down-and-in'.
    Note: discrete monitoring makes knock-outs worth slightly more than the
    continuous-monitoring closed form (Broadie-Glasserman-Kou correction).
    """
    paths = simulate_gbm(S0, T, r, sigma, n_paths, n_steps, q, antithetic, seed)
    direction, kind = barrier_type.split("-and-")
    if direction == "up":
        hit = (paths >= barrier).any(axis=1)
    elif direction == "down":
        hit = (paths <= barrier).any(axis=1)
    else:
        raise ValueError("barrier_type must start with 'up' or 'down'")
    alive = ~hit if kind == "out" else hit

    Y = np.exp(-r * T) * _vanilla(paths[:, -1], K, option) * alive
    return _summarise(Y, antithetic)


# ---------------------------------------------------------------- American (LSM)
def price_american_lsm(S0, K, T, r, sigma, q=0.0, option="put", n_steps=50,
                       n_paths=100_000, degree=3, seed=None):
    """American option via Longstaff-Schwartz least-squares Monte Carlo.

    At each exercise date (backwards), regress discounted future cash flows on
    a polynomial in S for in-the-money paths, and exercise where the immediate
    payoff beats the estimated continuation value.
    """
    paths = simulate_gbm(S0, T, r, sigma, n_paths, n_steps, q, seed=seed)
    dt = T / n_steps
    df = np.exp(-r * dt)

    cash = _vanilla(paths[:, -1], K, option)  # value if held to maturity
    for t in range(n_steps - 1, 0, -1):
        cash *= df
        St = paths[:, t]
        exercise = _vanilla(St, K, option)
        itm = exercise > 0
        if itm.sum() <= degree + 1:
            continue
        x = St[itm] / K  # normalise for numerical stability
        coeffs = np.polynomial.polynomial.polyfit(x, cash[itm], degree)
        continuation = np.polynomial.polynomial.polyval(x, coeffs)
        ex_now = exercise[itm] > continuation
        idx = np.where(itm)[0][ex_now]
        cash[idx] = exercise[idx]

    cash *= df
    # Can't be worth less than exercising immediately at t=0
    price = max(cash.mean(), _vanilla(np.array([S0]), K, option)[0])
    return MCResult(price, cash.std(ddof=1) / np.sqrt(n_paths), n_paths)


# ---------------------------------------------------------------- Greeks
def greeks_european(S0, K, T, r, sigma, q=0.0, option="call", n_paths=200_000,
                    bump=0.01, seed=42):
    """Delta, gamma, vega by finite differences with common random numbers
    (same seed for every bump) — reusing the draws keeps the noise tiny."""
    def p(S=S0, vol=sigma):
        return price_european(S, K, T, r, vol, q, option, n_paths,
                              antithetic=True, seed=seed).price

    h = bump * S0
    up, mid, dn = p(S0 + h), p(), p(S0 - h)
    vega = (p(vol=sigma + 0.01) - p(vol=sigma - 0.01)) / 0.02
    return {
        "price": mid,
        "delta": (up - dn) / (2 * h),
        "gamma": (up - 2 * mid + dn) / h**2,
        "vega": vega,
    }
