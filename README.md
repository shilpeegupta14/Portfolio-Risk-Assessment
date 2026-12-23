# Portfolio Risk Assessment

**Multivariate Geometric Brownian Motion · Monte Carlo Simulation · Tail-Risk Estimation · Importance Sampling**

A notebook-based portfolio risk study that downloads historical asset prices, estimates cross-asset dependence, simulates correlated future price paths with **multivariate Geometric Brownian Motion (GBM)**, and examines the resulting portfolio-value distribution. It also compares standard Monte Carlo with likelihood-ratio-weighted **importance sampling** for estimating a low-probability portfolio downside event.

> **Scope:** This repository documents the implementation and the results saved in the attached notebook. It is an educational/research simulation, not investment advice or a price forecast.

## Contents

- [Project at a glance](#project-at-a-glance)
- [Notebook example](#notebook-example)
- [Workflow](#workflow)
- [Mathematical formulation](#mathematical-formulation)
- [Recorded results](#recorded-results)
- [Visualizations](#visualizations)
- [Run the notebook](#run-the-notebook)
- [Implementation notes and limitations](#implementation-notes-and-limitations)

## Project at a glance

The notebook implements the following workflow:

1. Accept asset tickers and the number of shares held for each asset.
2. Download historical close-price data from Yahoo Finance using `yfinance`, starting on **2012-01-01**.
3. Compute daily returns, per-asset means and volatilities, and the return-correlation matrix.
4. Apply Cholesky decomposition to generate correlated Gaussian innovations.
5. Simulate portfolio paths over **252 time points** using multivariate GBM (**251 forward daily updates** after the starting snapshot; **1,000 Monte Carlo paths** in the main experiment).
6. Inspect terminal portfolio values, percentile bands, lower-tail values, and maximum drawdowns.
7. Estimate a rare-event probability with standard Monte Carlo and importance sampling, then compare estimator variability.

### Example portfolio in the saved run

| Ticker | Shares |
|:--|--:|
| `AAPL` | 3 |
| `GOOGL` | 2 |
| `SPCX` | 1 |
| `ANT` | 5 |
| `NVDA` | 7 |

The notebook validates each entered ticker with a one-day Yahoo Finance history lookup. Confirm that each symbol resolves to the intended instrument before using a different portfolio.

## Notebook example

The notebook's saved output reports a **simulation starting value of $3,419.16**. This value is calculated from the most recent downloaded prices (`last_prices = data.iloc[-1]`) and the share quantities; it is not the portfolio value at the beginning of the 2012 historical window.

The main simulation uses:

| Parameter | Value |
|:--|--:|
| Historical data start | 2012-01-01 |
| Price points per path | 252 (including the starting snapshot) |
| Forward daily updates | 251 |
| Main Monte Carlo paths | 1,000 |
| Visible paths in path plots | 100 |
| Rare-event comparison | 100 independent trials per method |
| Convergence experiment | 2,000 simulations |

## Workflow

```mermaid
flowchart TD
    A[Input tickers and share quantities] --> B[Download historical prices with yfinance]
    B --> C[Compute daily returns]
    C --> D[Estimate means, volatilities, and correlations]
    D --> E[Cholesky factorization: C = L Lᵀ]
    E --> F[Generate independent Gaussian shocks Z]
    F --> G[Correlate shocks: ε = LZ]
    G --> H[Simulate asset prices with multivariate GBM]
    H --> I[Aggregate assets into portfolio paths]
    I --> J[Terminal-value distribution, quantiles, and drawdowns]
    I --> K[Define rare-event threshold K]
    K --> L[Shift Gaussian sampling distribution]
    L --> M[Apply likelihood-ratio weights]
    M --> N[Compare importance sampling with standard Monte Carlo]
```

## Mathematical formulation

### 1. Returns and dependence

For asset \(i\), the notebook calculates simple daily returns from close prices:

$$
r_{i,t} = \frac{S_{i,t}}{S_{i,t-1}} - 1
$$

The sample mean and standard deviation of these returns are used as the asset drift input and volatility estimate:

$$
\mu_i = \operatorname{mean}(r_{i,t}), \qquad
\sigma_i = \operatorname{std}(r_{i,t})
$$

Let \(\mathbf{C}\) be the correlation matrix of the daily return series. Cholesky decomposition gives:

$$
\mathbf{C} = \mathbf{L}\mathbf{L}^{\mathsf T}
$$

Independent standard-normal shocks are transformed into correlated shocks by:

$$
\mathbf{Z}_t \sim \mathcal{N}(\mathbf{0},\mathbf{I}), \qquad
\boldsymbol{\varepsilon}_t = \mathbf{L}\mathbf{Z}_t
$$

### 2. Multivariate Geometric Brownian Motion

The continuous-time GBM model is:

$$
dS_t = \mu S_t\,dt + \sigma S_t\,dW_t
$$

The notebook's discrete-time update for asset \(i\) is:

$$
S_{i,t+1} = S_{i,t}\exp\!\left[
\left(\mu_i - \frac{1}{2}\sigma_i^2\right)\Delta t
+ \sigma_i\sqrt{\Delta t}\,\varepsilon_{i,t}
\right]
$$

The implementation sets \(\Delta t=1\) for daily steps and uses the Cholesky-correlated innovations to preserve the estimated cross-asset dependence.

### 3. Portfolio valuation

For share quantities \(q_i\), simulated portfolio value at time \(t\) is:

$$
V_t = \sum_{i=1}^{A} q_i S_{i,t}
$$

where \(A\) is the number of assets. The simulation produces a distribution of terminal portfolio values \(V_T\), rather than a single deterministic outcome.

### 4. Simulation interval and lower-tail metrics

The notebook plots the median path and the pointwise 2.5th and 97.5th percentiles across simulated paths:

$$
\left[Q_{0.025}(V_t),\; Q_{0.975}(V_t)\right]
$$

Its 5% lower-tail calculations are defined on **terminal portfolio values**:

$$
q_{0.05} = Q_{0.05}(V_T)
$$

$$
\text{Lower-tail mean}_{0.05}
= \mathbb{E}\!\left[V_T\mid V_T \le q_{0.05}\right]
$$

The notebook labels these values `VaR (5%)` and `CVaR (5%)`. Because the calculations use portfolio value rather than a separately defined loss variable, they should be read as a **5th-percentile terminal value** and a **mean terminal value in the worst 5%**, respectively—not as conventional loss-denominated VaR/CVaR.

### 5. Maximum drawdown

For each simulated path, the drawdown at time \(t\) is measured against its running peak:

$$
DD_t = \frac{V_t}{\max_{0\le u\le t} V_u} - 1
$$

The path's maximum drawdown is the most negative drawdown over the horizon:

$$
MDD = \min_t DD_t
$$

### 6. Rare-event probability and importance sampling

For a low terminal-value threshold \(K\), standard Monte Carlo estimates:

$$
\widehat{p}_{\mathrm{MC}}
= \frac{1}{N}\sum_{k=1}^{N}
\mathbb{I}\!\left(V_T^{(k)} < K\right)
$$

Importance sampling draws Gaussian innovations from a shifted proposal distribution and corrects each sample with a likelihood ratio. For an independent standard-normal component sampled under \(\mathcal{N}(\delta,1)\), the likelihood ratio used by the notebook is:

$$
w(z) = \frac{\phi(z;0,1)}{\phi(z;\delta,1)}
= \exp\!\left(-\delta z + \frac{1}{2}\delta^2\right)
$$

The joint weight is the product across assets and time steps (computed as a sum in log space). The weighted estimator is:

$$
\widehat{p}_{\mathrm{IS}}
= \frac{1}{N}\sum_{k=1}^{N}
\mathbb{I}\!\left(V_{T,\mathrm{IS}}^{(k)} < K\right)
\,w\!\left(\mathbf{Z}^{(k)}\right)
$$

The saved notebook uses a pilot 1st-percentile terminal-value threshold and a mild negative sampling shift (`bias_shift = -0.15`). The likelihood ratio compensates for sampling from the shifted distribution.

## Recorded results

The following values are taken from the **saved notebook outputs**. They describe one run and are not guaranteed to repeat exactly when the notebook is re-executed.

### Main 1,000-path simulation

| Metric | Recorded value |
|:--|--:|
| Simulation starting portfolio value | **$3,419.16** |
| Mean terminal portfolio value | $121,049.59 |
| Median terminal portfolio value | $72,716.16 |
| Standard deviation of terminal values | $160,058.22 |
| Minimum terminal value | $5,359.84 |
| Maximum terminal value | $1,803,971.65 |
| 5th-percentile terminal value (`VaR_5` in notebook) | **$14,569.78** |
| 95th-percentile terminal value | $366,911.72 |
| Mean terminal value in the worst 5% (`CVaR_5` in notebook) | **$10,891.80** |

The terminal-value histogram is strongly right-skewed in this recorded run. The large spread between the median, upper percentile, and maximum also illustrates the uncertainty produced by the GBM assumptions.

### Historical daily-return correlation

The saved correlation heatmap reports the largest pairwise correlation as **0.72 between GOOGL and NVDA**. Other notebook observations include correlations of **0.56** for SPCX–NVDA, **0.52** for SPCX–ANT, and **0.42** for AAPL–NVDA.

### Rare-event comparison: 100-trial experiment

The rare-event threshold is the 1st percentile of the standard Monte Carlo terminal values:

$$
K = \$8{,}372.71
$$

| Estimator statistic | Standard Monte Carlo | Importance Sampling |
|:--|--:|--:|
| Mean probability estimate | 0.007710 | 0.007857 |
| Standard deviation across trials | 0.002775 | 0.002312 |
| Coefficient of variation | 0.3600 | 0.2943 |

The notebook reports a **1.44× variance-reduction factor** for this 100-trial comparison.

### Rare-event convergence: 2,000-sample experiment

A separate experiment uses 2,000 samples and fixed random seeds for the two methods:

| Metric | Standard Monte Carlo | Importance Sampling |
|:--|--:|--:|
| Probability estimate | 0.006500 | 0.005301 |
| Approximate 95% interval | [0.002977, 0.010023] | [0.002610, 0.007991] |

Additional recorded values:

- Variance-reduction factor: **1.71×**
- Importance-sampling weight effective sample size: **1,954 / 2,000**
- Event frequency under the importance-sampling proposal: **0.7500%**
- Scaled Gaussian mean shift: approximately **−0.004234**

The 1.44× and 1.71× values come from two different experiments in the notebook and should not be treated as competing estimates from the same run.

## Visualizations

All figures below are extracted from the notebook's saved outputs.

### Historical portfolio and estimated dependence

![Historical portfolio value from the notebook](assets/historical_portfolio_value.png)

*Historical portfolio-value series assembled from the downloaded prices. See the implementation notes below for how missing historical prices are handled.*

![Correlation heatmap of daily asset returns](assets/daily_return_correlation.png)

### Simulated portfolio paths

![1,000-path Monte Carlo simulation with 100 paths displayed](assets/monte_carlo_paths.png)

![Historical portfolio series joined to 100 simulated future paths](assets/historical_and_simulated_paths.png)

![Median simulated portfolio value and pointwise 95 percent simulation band](assets/portfolio_value_interval.png)

### Terminal-value distribution and risk summaries

![Histogram of simulated terminal portfolio values](assets/terminal_value_distribution.png)

![Terminal portfolio-value histogram annotated with the notebook's VaR and CVaR calculations](assets/var_cvar_tail.png)

![Boxplot of simulated terminal portfolio values](assets/terminal_value_boxplot.png)

![Distribution of maximum drawdowns across simulated paths](assets/maximum_drawdown_distribution.png)

### Importance-sampling diagnostics

![Cumulative rare-event probability estimates from standard Monte Carlo and importance sampling](assets/rare_event_convergence.png)

![Distribution of likelihood-ratio weights on a logarithmic frequency scale](assets/importance_sampling_weights.png)

## Run the notebook

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. Create an environment and install dependencies

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 3. Launch Jupyter

```bash
jupyter lab notebooks/Portfolio_Risk_Assessment1.ipynb
```

Run the notebook from top to bottom. When prompted, enter holdings one per line in the format `TICKER QUANTITY`, then enter `done` to finish. The notebook retrieves price history from Yahoo Finance, so an internet connection and valid Yahoo Finance symbols are required.

### Dependencies

The notebook imports:

- `yfinance` — historical market data
- `numpy` — numerical operations and Monte Carlo simulation
- `pandas` — price and return time series
- `matplotlib` — plots
- `seaborn` — correlation heatmap
- `jupyter` — notebook environment

## Implementation notes and limitations

- **Dynamic market data:** `yfinance` downloads current available history at execution time. The saved charts and numbers are a snapshot; later runs can differ as market data is updated.
- **Price-adjustment setting:** the notebook calls `yf.download(...)["Close"]` without explicitly setting `auto_adjust`. The saved run includes a `yfinance` warning that the default for `auto_adjust` has changed. Set this argument explicitly when reproducible price-adjustment behavior is important.
- **Missing historical prices:** the historical aggregate chart uses `data.fillna(0)` before multiplying prices by share quantities. This assigns zero contribution to assets for dates with missing prices and can distort the early portfolio history. Consider using a common valid date range or an explicit missing-data policy before interpreting the historical chart.
- **Simulation starting value:** the variable named `initial_portfolio_value` is calculated from the latest row of downloaded prices. It is the simulation's starting valuation, not the portfolio value on 2012-01-01.
- **Simulation interval:** the shaded 2.5th–97.5th percentile region is a pointwise central simulation band across paths. It is not a confidence interval for an estimated mean, nor a guarantee about future outcomes.
- **VaR/CVaR naming:** the notebook applies the 5th percentile and lower-tail average to terminal portfolio values. Conventional loss-based VaR/CVaR require defining a loss variable first; the saved metrics are therefore described here as lower-tail terminal-value measures.
- **Stochastic variability:** the main 1,000-path simulation and the 100-trial comparison do not set a fixed random seed. Re-execution can produce different estimates and plots. The separate 2,000-sample convergence experiment sets seeds (`42` for MC and `123` for IS).
- **Model risk:** GBM assumes lognormal price evolution with parameters estimated from historical daily returns. It does not explicitly model jumps, changing volatility, changing correlations, market frictions, or parameter-estimation uncertainty.
- **Rare-event benchmark:** the notebook compares two simulation estimators; it does not provide a closed-form ground-truth probability for the selected event.

## Project structure

```text
.
├── README.md
├── requirements.txt
├── notebooks/
│   └── Portfolio_Risk_Assessment1.ipynb
└── assets/
    ├── historical_portfolio_value.png
    ├── daily_return_correlation.png
    ├── monte_carlo_paths.png
    ├── historical_and_simulated_paths.png
    ├── portfolio_value_interval.png
    ├── terminal_value_distribution.png
    ├── var_cvar_tail.png
    ├── terminal_value_boxplot.png
    ├── maximum_drawdown_distribution.png
    ├── rare_event_convergence.png
    └── importance_sampling_weights.png
```
