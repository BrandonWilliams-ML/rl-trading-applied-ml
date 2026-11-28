# Reinforcement Learning Trading System

An end-to-end applied machine learning project that investigates
Proximal Policy Optimization (PPO) for long-only, single-asset trading.
The project includes custom Gymnasium environments, causal
market-feature engineering, chronological evaluation, multi-seed
experiments, walk-forward analysis, a FastAPI inference service, Docker
packaging, and automated tests.

> **Research project, not investment advice.** The experiments are
> historical simulations on one asset (AAPL). Results do not establish a
> live trading edge and should not be interpreted as evidence of future
> performance.

## Project Overview

The system uses daily AAPL market data to train PPO agents that choose
portfolio exposure. It explores two action designs:

-   **Binary allocation:** hold cash or switch to a fully invested long
    position.
-   **Continuous allocation:** choose a target long exposure between 0%
    and 100%.

The experiments compare model performance with buy-and-hold benchmarks
and examine sensitivity to random seeds, exploration settings,
action-space design, and a volatility-based reward penalty.

The inference service loads a trained PPO policy and a training-fitted
feature scaler, accepts recent OHLCV bars, and returns a target
portfolio exposure.

## Repository Structure

``` text
rl-trading-applied-ml/
├── .github/
│   └── workflows/
│       └── ci.yml
├── artifacts/
│   └── ppo_experiment_4/
│       └── seed_7/
│           ├── metadata.json
│           └── ppo_trading.zip
├── data/
│   ├── raw/
│   └── processed/
│       └── scaler.json
├── results/
├── scripts/
│   ├── download_data.py
│   ├── prepare_data.py
│   └── validate_data.py
├── src/
│   └── rl_trading/
│       ├── __init__.py
│       ├── api.py
│       ├── continuous_env.py
│       ├── data.py
│       ├── env.py
│       ├── features.py
│       ├── metrics.py
│       ├── predict.py
│       └── risk_adjusted_env.py
├── tests/
│   ├── test_data.py
│   ├── test_env.py
│   ├── test_features.py
│   ├── test_metrics.py
│   └── test_predict.py
├── .dockerignore
├── .gitignore
├── Dockerfile
├── pyproject.toml
├── requirements.txt
├── train.py
├── train_multi_seed.py
├── train_exploration_experiment.py
├── train_experiment_2.py
├── train_experiment_3.py
├── train_experiment_4.py
├── evaluate.py
├── evaluate_multi_seed.py
├── evaluate_entropy_experiment.py
├── evaluate_experiment_2.py
├── evaluate_experiment_3.py
├── evaluate_experiment_4.py
└── walk_forward.py
```

Generated raw market data, processed train/test datasets, and experiment
outputs are excluded from version control. The inference scaler and the
model artifact used by the API are included.

## Data

-   **Instrument:** Apple Inc. (AAPL)
-   **Source:** Yahoo Finance, retrieved with `yfinance`
-   **Frequency:** Daily
-   **Requested date range:** 2010-01-01 through 2025-12-31
-   **Price handling:** `auto_adjust=True`

The adjusted OHLCV series is used for feature generation and simulation.
This is a simplified historical research setup, not a broker-grade
execution or corporate-action accounting system.

### Data preparation

The preparation pipeline validates the source data, constructs features,
removes rows with unavailable rolling-window values, and splits
observations chronologically:

  Split            Observations Date range
  -------------- -------------- --------------------------
  Training                3,211 2010-01-19 to 2022-10-18
  Test                      803 2022-10-19 to 2025-12-31
  Total usable            4,014 2010-01-19 to 2025-12-31

The standardization parameters are fitted on the training split only and
then applied to the test split. This avoids using test-period statistics
to scale training observations.

### Engineered features

The observation includes seven market features:

-   One-day return
-   Five-day return
-   Intraday high-low range
-   Close-to-open return
-   Log trading volume
-   Five-day volume change
-   Ten-day rolling return volatility

Features use current and historical market observations; future prices
are not used to construct the input features.

## Trading Environment

The environments are implemented with Gymnasium and use a long-only,
single-asset portfolio.

Common simulation assumptions:

-   Initial cash: `$10,000`
-   Transaction cost: `0.1%`
-   Fractional shares: enabled
-   Short selling: not supported
-   Observation: seven standardized market features plus portfolio
    exposure and cash fraction
-   Reward: logarithmic change in portfolio equity, with the
    risk-adjusted experiment applying an additional rolling-volatility
    penalty

The binary environment exposes hold and allocation-switch actions. The
continuous environment accepts a target exposure in the interval
`[0, 1]`.

The environment advances through daily observations and models execution
at the next trading day's close. This is a simplified execution
convention and does not model market impact, order-book liquidity,
partial fills, taxes, or broker-specific constraints.

## Model and Training

The agents use Proximal Policy Optimization (PPO) from
Stable-Baselines3.

The experiments vary training configuration and environment design. The
principal experiments include:

  -----------------------------------------------------------------------
  Experiment                          Change investigated
  ----------------------------------- -----------------------------------
  Baseline                            Binary cash/long allocation

  Multi-seed baseline                 Baseline evaluated across five
                                      random seeds

  Exploration                         Entropy coefficient increased to
                                      `0.01`

  Experiment 2                        Modified PPO training configuration

  Experiment 3                        Continuous target-exposure action
                                      space

  Experiment 4                        Continuous allocation with a
                                      rolling-volatility reward penalty
  -----------------------------------------------------------------------

The training and evaluation scripts are kept separately so that the
experiments can be reproduced and compared. Experiment outputs are
written under `results/` and are not committed to the repository.

## Experimental Results

Results below summarize the recorded experiments. Returns are historical
simulation results over the stated test periods, not forecasts.

### Baseline: multi-seed sensitivity

The binary-action baseline showed substantial sensitivity to random
seed:

    Seed   Total return   Sharpe   Maximum drawdown   Trades
  ------ -------------- -------- ------------------ --------
       7         21.05%    0.720              0.10%        8
      21          5.28%    0.252              9.61%       14
      42         95.42%    0.919             33.36%        3
      84          0.00%    0.000              0.00%        0
     123          6.14%    0.744              0.10%        2

Seed 42 was an outlier rather than a representative outcome. The spread
across seeds indicates that the baseline policy was not robust.

### Exploration experiment

Increasing the entropy coefficient to `0.01` changed the distribution of
outcomes:

  Metric               Baseline mean   Exploration mean
  ------------------ --------------- ------------------
  Total return                25.58%             46.30%
  Sharpe ratio                 0.527              0.467
  Maximum drawdown             8.63%             22.12%
  Trades                         5.4               10.2

The exploration setting increased average return in this experiment but
also increased average drawdown and trading activity. It did not
establish a consistently superior configuration.

### Experiment 3: continuous allocation

The continuous-action policy generally selected very low portfolio
exposure:

  Metric               Mean across five seeds
  ------------------ ------------------------
  Total return                          2.46%
  Sharpe ratio                          0.147
  Maximum drawdown                      1.33%
  Average exposure                      0.31%
  Trades                                  7.0

The low exposure explains much of the limited portfolio movement. The
policy did not demonstrate a robust improvement over the benchmark.

### Experiment 4: risk-adjusted continuous allocation

Adding a rolling-volatility penalty produced the following five-seed
summary:

  Metric                Mean   Median
  ------------------ ------- --------
  Total return         3.07%    0.43%
  Sharpe ratio         0.446    0.536
  Maximum drawdown     1.11%    0.82%
  Average exposure     0.30%    0.41%
  Trades                 7.0      ---

Seed 7, used as the API demonstration artifact, produced:

  Metric               Result
  ------------------ --------
  Total return          8.81%
  Sharpe ratio          0.774
  Maximum drawdown      1.31%
  Average exposure      0.46%
  Trades                   13

The seed 7 checkpoint is included to demonstrate model loading and
inference. It is not presented as a statistically established best model
or a robust trading strategy.

### Walk-forward evaluation

An expanding-window walk-forward experiment evaluated five seeds over
calendar-year test folds from 2022 through 2025. Each fold trained on
data available before its test year and used a fold-specific scaler
fitted only on its training data.

Across 20 seed/fold evaluations:

-   PPO beat buy-and-hold in 5 comparisons.
-   PPO tied buy-and-hold in 2 comparisons.
-   PPO underperformed buy-and-hold in 13 comparisons.
-   Mean PPO total return was approximately `1.42%`.
-   Mean buy-and-hold total return was approximately `18.57%`.
-   Mean PPO maximum drawdown was approximately `12.44%`.
-   Mean PPO Sharpe ratio was approximately `0.234`.

These walk-forward years were also examined in earlier experiments on
the project dataset; they should not be described as a completely
untouched final holdout. Overall, the walk-forward results do not
support a claim that the learned strategy consistently outperforms
buy-and-hold.

## Performance Metrics

The evaluation pipeline reports:

-   Total return
-   Compound annual growth rate (CAGR)
-   Annualized Sharpe ratio
-   Maximum drawdown
-   Number of trades

Benchmark comparisons include buy-and-hold and, where applicable, a
same-entry comparison. Results should be interpreted together: a high
return from one seed does not establish robustness, and low drawdown can
simply reflect very low market exposure.

## Inference API

The FastAPI application is implemented in `src/rl_trading/api.py`. It
loads the included Experiment 4, seed 7 PPO checkpoint and the processed
feature scaler.

Endpoints:

  -----------------------------------------------------------------------
  Endpoint                            Purpose
  ----------------------------------- -----------------------------------
  `GET /`                             Service information

  `GET /health`                       Health and model-load status

  `POST /predict`                     Generate a target-exposure
                                      prediction from recent market bars
  -----------------------------------------------------------------------

The prediction pipeline validates incoming OHLCV data, constructs the
latest causal features, applies the saved training scaler, builds the
portfolio observation, and runs deterministic PPO inference. The
response includes the latest date and close, portfolio equity, current
exposure, and predicted target exposure.

Interactive API documentation is available at `/docs` when the service
is running.

## Run Locally

Python 3.11 is the Docker runtime. A compatible Python environment with
the project dependencies is required for local execution.

``` bash
git clone https://github.com/BrandonWilliams-ML/rl-trading-applied-ml.git
cd rl-trading-applied-ml

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install .
```

### Download and prepare data

``` bash
python scripts/download_data.py
python scripts/validate_data.py
python scripts/prepare_data.py
```

The scripts create the raw and processed data files locally. Generated
data files are excluded from version control.

### Run tests and linting

``` bash
ruff check .
pytest -q
```

### Start the API

``` bash
uvicorn rl_trading.api:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000/docs` to inspect and call the API.

The API uses the included model checkpoint and scaler by default. Model
and scaler paths can be configured through the environment variables
supported by the application.

## Docker

Build the image:

``` bash
docker build -t rl-trading-api .
```

Run the service:

``` bash
docker run --rm -p 8000:8000 rl-trading-api
```

Check health:

``` bash
curl http://127.0.0.1:8000/health
```

The container exposes port `8000` and starts Uvicorn with
`rl_trading.api:app`.

## Continuous Integration

GitHub Actions runs the repository's automated checks using the workflow
in `.github/workflows/ci.yml`. The test suite covers feature
engineering, data handling, environment behavior, metrics, and
prediction logic.

## Limitations

-   The research uses one equity ticker and daily historical data.
-   Historical simulation does not reproduce live execution, market
    impact, slippage beyond the configured transaction cost, taxes, or
    broker behavior.
-   PPO results are sensitive to random seed and training configuration.
-   The continuous policies often selected very low exposure.
-   Walk-forward results generally underperformed buy-and-hold.
-   Previously examined test periods are not independent evidence of
    future performance.
-   The included checkpoint is a deployment demonstration artifact, not
    a recommendation to trade.

## Technology Stack

-   Python
-   pandas and NumPy
-   Gymnasium
-   Stable-Baselines3 / PPO
-   PyTorch
-   scikit-learn-style training-only standardization implemented in the
    project pipeline
-   FastAPI and Uvicorn
-   Docker
-   pytest and Ruff
-   GitHub Actions

## License

No license is currently specified. All rights and reuse permissions
remain with the repository owner unless a license is added.
