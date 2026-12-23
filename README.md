# Multivariate GBM and Portfolio Tail-Risk Estimation

A Python notebook for constructing a user-defined stock portfolio, estimating historical return dependencies, simulating correlated asset-price paths with **Multivariate Geometric Brownian Motion (GBM)**, and examining portfolio downside risk. The notebook also experiments with **Importance Sampling** to estimate a low-probability portfolio-value event.

> **Scope:** This is an educational Monte Carlo modelling project. It is not a price forecast or investment advice. The outputs depend on the selected tickers, the downloaded price history, and the model assumptions.

## Project overview

The workflow starts with user-entered ticker symbols and share quantities. It downloads historical closing-price data through `yfinance`, estimates daily returns and their correlation matrix, and uses Cholesky decomposition to generate correlated Gaussian shocks. Those shocks drive multivariate GBM simulations for a 252-trading-day horizon.

```mermaid
flowchart TD
    A[Enter ticker symbols and share quantities] --> B[Download historical prices with yfinance]
    B --> C[Compute daily returns]
    C --> D[Estimate mean returns, volatility and correlation]
    D --> E[Cholesky factorisation of correlation matrix]
    E --> F[Generate correlated Gaussian shocks]
    F --> G[Simulate asset paths with multivariate GBM]
    G --> H[Aggregate asset paths into portfolio values]
    H --> I[Distribution, percentiles and drawdowns]
    H --> J[Lower-tail portfolio-value metrics]
    H --> K[Define rare-event threshold]
    K --> L[Compare Monte Carlo and Importance Sampling]
```

## Features

- Accepts a custom portfolio as ticker / quantity pairs.
- Retrieves historical price series using `yfinance`.
- Computes daily percentage returns, mean returns, volatilities, and a correlation matrix.
- Uses Cholesky decomposition to introduce cross-asset dependence into Gaussian innovations.
- Simulates 1,000 portfolio trajectories over 252 daily time steps by default.
- Visualises sample simulated paths, terminal-value distributions, percentile bands, and maximum drawdowns.
- Calculates the fifth-percentile terminal portfolio value and the average terminal value in the worst five percent of simulations.
- Implements a likelihood-ratio Importance Sampling experiment for a rare event of the form `V_end < K`.

## Mathematical framework

### 1. Daily returns and dependence

For asset \(i\), the notebook calculates simple daily returns:

$$
r_{i,t} = \frac{S_{i,t}}{S_{i,t-1}} - 1.
$$

The historical sample mean and standard deviation of each return series are used as the GBM drift and volatility inputs:

$$
\mu_i = \operatorname{mean}(r_i), \qquad
\sigma_i = \operatorname{std}(r_i).
$$

The sample correlation matrix of the daily returns is denoted by \(\mathbf{C}\). Its Cholesky factor \(\mathbf{L}\) satisfies:

$$
\mathbf{C} = \mathbf{L}\mathbf{L}^{\mathsf T}.
$$

At each time step, independent standard-normal shocks are transformed into correlated shocks:

$$
\mathbf{Z}_t \sim \mathcal{N}(\mathbf{0},\mathbf{I}),
\qquad
\boldsymbol{\varepsilon}_t = \mathbf{L}\mathbf{Z}_t.
$$

### 2. Multivariate Geometric Brownian Motion

The continuous-time single-asset GBM model is:

$$
dS_t = \mu S_t\,dt + \sigma S_t\,dW_t.
$$

The notebook uses the corresponding discrete-time update for each asset:

$$
S_{i,t+1} = S_{i,t}\exp\!\left[
\left(\mu_i - \frac{1}{2}\sigma_i^2\right)\Delta t
+ \sigma_i\sqrt{\Delta t}\,\varepsilon_{i,t}
\right].
$$

Here, \(\Delta t=1\) represents one trading-day step in the notebook. The Cholesky-transformed shock \(\varepsilon_{i,t}\) couples asset movements according to the estimated historical correlation matrix.

### 3. Portfolio valuation

For share quantities \(q_i\) and simulated asset prices \(S_{i,t}\), portfolio value at time \(t\) is:

$$
V_t = \sum_{i=1}^{n} q_i S_{i,t}.
$$

The simulation produces an empirical distribution of terminal portfolio values \(V_T\), rather than a single projected value.

### 4. Lower-tail portfolio-value measures

The notebook labels the fifth percentile of terminal portfolio values as `VaR_5` and the mean of values at or below that threshold as `CVaR_5`:

$$
Q_{0.05}(V_T) = \operatorname{Percentile}_{5}(V_T),
$$

$$
\operatorname{LowerTailMean}_{5\%}
= \mathbb{E}\left[V_T\mid V_T\leq Q_{0.05}(V_T)\right].
$$

**Terminology note:** these calculations are lower-tail *portfolio-value* statistics. They are not conventional loss-based VaR / CVaR unless a loss variable is defined first (for example, \(L=V_0-V_T\)) and the appropriate upper tail of \(L\) is analysed.

### 5. Maximum drawdown

For each simulated portfolio path, the running peak and drawdown are:

$$
P_t = \max_{0\leq s\leq t} V_s,
\qquad
D_t = \frac{V_t}{P_t}-1.
$$

The path's maximum drawdown is the most negative drawdown over the simulation horizon:

$$
\operatorname{MDD} = \min_t D_t.
$$

### 6. Importance Sampling for a rare event

For a threshold \(K\), the target event is \(V_T<K\). Standard Monte Carlo estimates its probability using an indicator:

$$
\widehat{p}_{\mathrm{MC}}
= \frac{1}{N}\sum_{j=1}^{N}
\mathbb{I}\!\left(V_T^{(j)}<K\right).
$$

The notebook also samples Gaussian innovations from a shifted proposal distribution. If an independent standard-normal innovation is sampled under \(Q=\mathcal{N}(m,1)\), the likelihood ratio of the original density \(P=\mathcal{N}(0,1)\) to the shifted density is:

$$
w(z)=\frac{p(z)}{q(z)}
=\exp\!\left(-mz+\frac{m^2}{2}\right).
$$

The joint likelihood weight is the product over the asset and time dimensions. The weighted estimate is:

$$
\widehat{p}_{\mathrm{IS}}
=\frac{1}{N}\sum_{j=1}^{N}
\mathbb{I}\!\left(V_{T,\mathrm{IS}}^{(j)}<K\right)w_j.
$$

The likelihood ratio corrects for sampling from the shifted distribution. In practice, the shift must be chosen carefully: an overly aggressive shift can make weights highly variable and destabilise a finite-sample estimate.

## Visualisations

The following images are extracted from the saved notebook outputs. They show the figures produced by that notebook run; they are not recomputed by this README.

### Historical portfolio and estimated dependence

**Historical portfolio value**

![Historical portfolio value](assets/historical_portfolio_value.png)

**Correlation matrix of daily returns**

![Daily return correlation heatmap](assets/daily_return_correlation_heatmap.png)

For the saved run, the heatmap shows the strongest displayed pairwise correlation between **GOOGL and NVDA (0.72)**, followed by **NVDA and SPCX (0.58)** and **ANT and SPCX (0.54)**. These are sample correlations from the selected tickers and downloaded date range, not fixed properties of the assets.

### Monte Carlo price paths

**100 example portfolio paths from the 1,000 simulated paths**

![Monte Carlo simulated paths](assets/monte_carlo_simulated_paths.png)

**Historical series joined to simulated paths**

![Historical and simulated portfolio paths](assets/historical_and_simulated_paths.png)

### Terminal-value distribution and downside risk

**Distribution of simulated terminal portfolio values**

![Terminal portfolio value distribution](assets/terminal_portfolio_value_distribution.png)

**Pointwise 2.5th, 50th and 97.5th percentile band over time**

![Pointwise percentile band](assets/pointwise_percentile_band.png)

The shaded region is an empirical percentile band calculated independently at each time step. It should not be interpreted as a confidence interval for an estimated model parameter or as a simultaneous guarantee that an entire path will remain inside the band.

**Lower-tail terminal-value metrics**

![Lower-tail value metrics](assets/lower_tail_value_metrics.png)

**Terminal portfolio-value boxplot**

![Terminal value boxplot](assets/terminal_value_boxplot.png)

**Distribution of maximum drawdowns**

![Maximum drawdown distribution](assets/maximum_drawdown_distribution.png)

### Rare-event estimation

**Running probability estimates: Standard Monte Carlo vs Importance Sampling**

![Importance sampling convergence plot](assets/importance_sampling_convergence.png)

This is the convergence figure saved in the notebook. Its Importance Sampling curve remains materially below the 1% reference line over the displayed 2,000 samples. It should therefore be treated as a diagnostic plot, not as evidence that the plotted Importance Sampling estimator converges faster or more accurately in this run. See the implementation notes below.

## Configuration in the notebook

| Parameter | Saved notebook setting |
|---|---:|
| Historical data start | `2012-01-01` |
| Simulation horizon | `252` time steps |
| Monte Carlo simulations | `1,000` |
| Visible example paths | `100` |
| Percentile band | `2.5th`, `50th`, `97.5th` |
| Tail-value threshold | `5th percentile` |
| Rare-event threshold | `1st percentile` of a standard Monte Carlo terminal-value sample |
| Efficiency comparison | `10` independent trials for each estimator |
| Convergence visualisation | `2,000` samples |

### Saved-run output snapshot (provisional)

The notebook contains the following printed values for its saved run:

| Quantity | Saved output |
|---|---:|
| Initial portfolio value | `$3,382.78` |
| Mean terminal portfolio value | `$83,659.89` |
| Median terminal portfolio value | `$52,270.84` |
| 5th-percentile terminal value | `$12,055.74` |
| Mean terminal value in the worst 5% | `$9,230.49` |
| Rare-event threshold (1st-percentile terminal value) | `$7,758.56` |
| Standard Monte Carlo rare-event estimate (10-trial mean) | `0.012200` |
| Importance Sampling estimate (10-trial mean) | `0.009979` |
| Observed variance ratio (MC variance / IS variance) | `1.56×` |

**These are notebook-recorded outputs, not validated performance claims.** They were generated before correcting the ticker/share ordering issue described below. Regenerate the simulations and figures after applying the alignment fix before citing these values in a report or resume. The observed `1.56×` ratio is based on the dispersion of 10 trial-level estimates and should not be described as a large improvement.

## Setup and usage

### Requirements

- Python 3.9+
- Jupyter Notebook or JupyterLab
- Internet access for downloading market data through Yahoo Finance

Install the notebook dependencies:

```bash
pip install yfinance numpy pandas matplotlib seaborn jupyter
```

### Run

1. Clone or download this repository.
2. Open `Multivariate-GBM-and-Tail-Risk-Estimate.ipynb` in Jupyter.
3. Run the cells from top to bottom.
4. Enter each ticker and quantity when prompted, using the format:

   ```text
   AAPL 3
   GOOGL 2
   done
   ```

5. Review the historical plots, correlation heatmap, simulated paths, terminal-value statistics, and rare-event experiment.

The notebook retrieves fresh data when run, so output values and plots can change over time.

## Important implementation notes before interpreting results

The figures and printed values above are the outputs stored in the uploaded notebook. On inspection, the notebook has a few issues that should be corrected and the notebook rerun before using its numerical results as validated portfolio analytics.

### 1. Align share quantities with the downloaded ticker columns

The saved run enters tickers in this order:

```text
AAPL, GOOGL, SPCX, ANT, NVDA
```

But the downloaded `yfinance` DataFrame columns in the saved output are ordered:

```text
AAPL, ANT, GOOGL, NVDA, SPCX
```

The notebook currently multiplies the downloaded columns by `shares` positionally. Because the orders differ, quantities can be applied to the wrong tickers in the historical valuation, initial portfolio value, and Monte Carlo aggregation.

After downloading `data`, align the assets and share quantities to the DataFrame columns before calculating returns or running simulations:

```python
shares_by_ticker = dict(zip(assets, shares))
assets = list(data.columns)
shares = np.array([shares_by_ticker[ticker] for ticker in assets], dtype=float)
```

Then rerun all downstream cells. Keep `assets`, `shares`, `last_prices`, `mean_returns`, `volatilities`, and the rows of the correlation matrix in this same order.

### 2. Use the same Importance Sampling shift in both experiments

The efficiency-comparison cell scales the shift as `bias_shift / sqrt(periods)`, whereas the convergence-plot cell applies `bias_shift` directly to every asset-time innovation. These are different proposal distributions. Use a consistent shift definition and likelihood-ratio calculation before comparing the two figures or drawing conclusions about convergence.

### 3. Interpret the saved risk labels carefully

The code computes a fifth-percentile terminal portfolio value and the average of terminal values below that percentile. These are useful lower-tail value summaries, but conventional loss-based VaR / CVaR should be calculated from an explicitly defined loss variable.

### 4. Treat the percentile band as pointwise

The plotted 2.5th-to-97.5th percentile region is recalculated at each time step across simulated paths. It is a pointwise simulation envelope, not a formal confidence interval for the underlying model.

### 5. Recheck markdown observations against the current run

One notebook markdown cell contains correlation observations mentioning `MSFT`, although the saved heatmap uses `AAPL`, `ANT`, `GOOGL`, `NVDA`, and `SPCX`. Use the actual computed heatmap / DataFrame for any interpretation rather than relying on that stale text.

## Assumptions and limitations

- GBM uses constant per-asset drift and volatility estimated from historical daily returns.
- Dependence is represented by a fixed historical correlation matrix and Gaussian innovations.
- The model does not explicitly include jumps, changing volatility, changing correlations, market microstructure, transaction costs, or portfolio rebalancing.
- Historical estimates may not represent future market behaviour.
- Assets with incomplete historical coverage can reduce the number of usable return observations when rows with missing returns are dropped.
- Importance Sampling performance depends on the proposal shift and the stability of likelihood weights.
- Yahoo Finance data availability, ticker coverage, and historical values may change.

## Technologies

`Python` · `NumPy` · `Pandas` · `yfinance` · `Matplotlib` · `Seaborn`

## Repository contents

```text
.
├── README.md
├── Multivariate-GBM-and-Tail-Risk-Estimate.ipynb
└── assets/
    ├── historical_portfolio_value.png
    ├── daily_return_correlation_heatmap.png
    ├── monte_carlo_simulated_paths.png
    ├── historical_and_simulated_paths.png
    ├── terminal_portfolio_value_distribution.png
    ├── pointwise_percentile_band.png
    ├── lower_tail_value_metrics.png
    ├── terminal_value_boxplot.png
    ├── maximum_drawdown_distribution.png
    └── importance_sampling_convergence.png
```
