# Monte Carlo Option Pricing

A vectorised Monte Carlo engine in Python for pricing vanilla and exotic options under risk-neutral Geometric Brownian Motion, checked against closed-form Black-Scholes benchmarks.

![convergence](examples/convergence.png)

## What it does

| Product | Method | Benchmark |
|---|---|---|
| European call/put | Exact terminal GBM sampling | Black-Scholes |
| Arithmetic Asian | Path simulation + geometric-Asian control variate (Kemna-Vorst) | Closed-form geometric Asian |
| Barrier (up/down, in/out) | Discretely monitored paths | In-out parity |
| American put | Longstaff-Schwartz least-squares MC | LSM (2001) paper value, 4.478 |
| Greeks (Δ, Γ, vega) | Finite differences with common random numbers | Black-Scholes Greeks |

**Variance reduction:** antithetic variates and control variates. Every price comes back with a standard error and a 95% confidence interval.

## Model

Under the risk-neutral measure:

$$dS_t = (r - q)\,S_t\,dt + \sigma S_t\,dW_t \quad\Rightarrow\quad S_{t+\Delta t} = S_t \exp\!\big[(r - q - \tfrac{1}{2}\sigma^2)\Delta t + \sigma\sqrt{\Delta t}\,Z\big]$$

The option price is the discounted expected payoff, $V_0 = e^{-rT}\,\mathbb{E}^{\mathbb{Q}}[\text{payoff}]$, estimated by the sample mean over $N$ paths. The standard error shrinks like $1/\sqrt{N}$, so variance reduction matters more than adding paths.

## Results (S=100, K=100, T=1, r=5%, σ=20%, 100k paths)

| | Price | Std. error |
|---|---|---|
| Black-Scholes call | 10.4506 | — |
| Plain MC | 10.358 | 0.046 |
| Antithetic | 10.401 | 0.033 |
| Control variate | 10.428 | 0.018 |
| Arithmetic Asian, plain | 5.843 | 0.0255 |
| Arithmetic Asian, geometric CV | 5.782 | **0.0007** (~1,300x variance reduction) |
| American put (LSM) | 6.087 | 0.023 (vs European put 5.574) |

## Usage

```bash
pip install -r requirements.txt
python examples/demo.py      # full report + convergence chart
pytest -q                    # 12 tests
```

```python
from mcpricer import price_european, price_asian, price_american_lsm

price_european(100, 100, 1.0, 0.05, 0.2, control_variate=True)
# MCResult(price=10.4275, se=0.0177, 95% CI=[10.3928, 10.4622])

price_american_lsm(36, 40, 1.0, 0.06, 0.2, option="put")
```

## Structure

```
mcpricer/
  paths.py          GBM path simulation (with antithetic option)
  pricer.py         European, Asian, barrier, American (LSM), Greeks
  black_scholes.py  Closed-form benchmarks
examples/demo.py    Report + convergence chart
tests/              Pricing accuracy, parity and benchmark tests
```

## Possible extensions

- Heston stochastic volatility or Merton jump-diffusion paths
- Quasi-Monte Carlo (Sobol sequences)
- Pathwise / likelihood-ratio Greeks
- Calibrating σ to market option prices
