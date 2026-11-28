# Applied Reinforcement Learning: PPO Trading Research Pipeline

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Gymnasium](https://img.shields.io/badge/Gymnasium-Environment-00d1b2)
![Stable Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO-orange)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Docker](https://img.shields.io/badge/Deployment-Docker-2496ED)
![Tests](https://img.shields.io/badge/Tests-pytest-brightgreen)

An end-to-end applied machine learning project exploring **Proximal Policy Optimization (PPO)** for long-only portfolio allocation using historical daily stock market data.

The project implements a custom Gymnasium trading environment, causal financial feature engineering, chronological model evaluation, multiple reinforcement learning experiments, a FastAPI inference service, and Docker-based deployment.

The primary objective is to demonstrate a reproducible applied ML workflow: data preparation, environment design, model training, experimentation, evaluation, inference, and deployment.

> **Disclaimer:** This is an educational research project, not investment advice or a production trading system. Historical backtest performance does not establish future profitability. The simulator uses simplified execution assumptions and does not model all real-world trading costs and risks. The API does not connect to a brokerage or execute orders.

## Project highlights

- Developed custom Gymnasium environments for reinforcement learning in portfolio allocation.
- Implemented causal OHLCV feature engineering using historical and current observations.
- Prevented preprocessing leakage through chronological data splitting and train-only feature scaling.
- Trained PPO agents using Stable-Baselines3.
- Explored discrete actions, continuous target exposure, entropy regularization, and risk-adjusted reward functions.
- Evaluated models across multiple random seeds and expanding-window walk-forward experiments.
- Compared agent performance against buy-and-hold benchmarks.
- Built a FastAPI inference service using the trained PPO model and saved preprocessing parameters.
- Containerized the inference service with Docker.
- Added automated tests and GitHub Actions CI.

## Architecture

```text
             Yahoo Finance
             AAPL Daily OHLCV
                    |
                    v
             Raw Market Data
                    |
                    v
             Data Validation
                    |
                    v
          Causal Feature Engineering
                    |
                    v
          Chronological Train/Test Split
                    |
                    v
           Train-Only Feature Scaling
                    |
                    v
             Gymnasium Environment
                    |
                    v
              PPO Training
                    |
                    v
          Reinforcement Learning Experiments
                    |
                    v
          Multi-Seed / Walk-Forward Evaluation
                    |
                    v
             Saved Model Artifacts
                    |
                    v
             FastAPI Inference
                    |
                    v
              Docker Image
                    |
                    v
          Target Exposure Prediction
```

## Technology stack

| Technology | Purpose |
|---|---|
| Python | Primary development language |
| NumPy | Numerical computation |
| Pandas | Market data processing |
| yfinance | Historical market data retrieval |
| Gymnasium | Custom reinforcement learning environments |
| Stable-Baselines3 | PPO implementation |
| PyTorch | Neural network training and inference |
| scikit-learn | Feature standardization |
| FastAPI | Model inference API |
| Pydantic | Request validation |
| Docker | Application containerization |
| pytest | Automated testing |
| Ruff | Code quality and linting |
| GitHub Actions | Continuous integration |

## Repository structure

```text
rl-trading-applied-ml/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── artifacts/
│   └── ppo_experiment_4/
│       └── seed_7/
│           ├── metadata.json
│           └── ppo_trading.zip
│
├── data/
│   ├── raw/
│   └── processed/
│       └── scaler.json
│
├── results/
│
├── scripts/
│   ├── download_data.py
│   ├── prepare_data.py
│   └── validate_data.py
│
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
│
├── tests/
│   ├── test_data.py
│   ├── test_env.py
│   ├── test_features.py
│   ├── test_metrics.py
│   └── test_predict.py
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── pyproject.toml
├── requirements.txt
├── README.md
│
├── train.py
├── train_multi_seed.py
├── train_exploration_experiment.py
├── train_experiment_2.py
├── train_experiment_3.py
├── train_experiment_4.py
│
├── evaluate.py
├── evaluate_multi_seed.py
├── evaluate_entropy_experiment.py
├── evaluate_experiment_2.py
├── evaluate_experiment_3.py
├── evaluate_experiment_4.py
│
└── walk_forward.py
```

Generated datasets, model artifacts, and experiment outputs are maintained separately from source code. Large generated files are not necessarily included in the Git repository.

## 1. Data collection

The project uses daily AAPL OHLCV data retrieved through Yahoo Finance and yfinance.

**Dataset configuration**

| Property | Value |
|---|---|
| Ticker | AAPL |
| Frequency | Daily |
| Start date | 2010-01-01 |
| End date | 2025-12-31 |
| Data source | Yahoo Finance |
| Price adjustment | `auto_adjust=True` |
| Input fields | Open, High, Low, Close, Volume |

Download the dataset:

```bash
python scripts/download_data.py \
  --ticker AAPL \
  --start 2010-01-01 \
  --end 2026-01-01
```

The end date is exclusive, so January 1, 2026, includes the full 2025 calendar year.

The downloaded dataset is saved under:

```text
data/raw/AAPL.csv
```

The data pipeline retains source metadata to support experiment reproducibility and data auditing.

## 2. Feature engineering

Seven causal features are calculated from OHLCV observations.

| Feature | Description |
|---|---|
| `return_1d` | One-day percentage return |
| `return_5d` | Five-day percentage return |
| `intraday_range` | High-low range relative to price |
| `close_open_return` | Close-to-open percentage return |
| `log_volume` | Log-transformed trading volume |
| `volume_change_5d` | Five-day volume percentage change |
| `volatility_10d` | Rolling ten-day return volatility |

All features use only current and historical market observations. No future observations are used in feature construction.

The same feature definitions are shared between model training, evaluation, and inference.

## 3. Data preparation and leakage prevention

Prepare the dataset:

```bash
python scripts/prepare_data.py \
  --input data/raw/AAPL.csv \
  --output-dir data/processed \
  --train-fraction 0.8
```

The preparation pipeline:

1. Validates the input OHLCV dataset.
2. Orders observations chronologically.
3. Calculates the seven causal features.
4. Removes rows without sufficient feature history.
5. Splits observations chronologically into training and testing datasets.
6. Calculates feature means and standard deviations using training data only.
7. Applies the training-fitted scaling parameters to both datasets.
8. Saves the preprocessing parameters for inference.

**Prepared dataset**

| Dataset | Observations | Date range |
|---|---:|---|
| Training | 3,211 | 2010-01-19 to 2022-10-18 |
| Testing | 803 | 2022-10-19 to 2025-12-31 |
| Total | 4,014 | 2010-01-19 to 2025-12-31 |

The scaler is saved as:

```text
data/processed/scaler.json
```

The inference service uses this same scaler rather than fitting new preprocessing parameters on incoming data.

This prevents test-period statistics from leaking into training and avoids a mismatch between training and serving transformations.

## 4. Reinforcement learning environment

Custom Gymnasium environments simulate long-only portfolio allocation.

The project explores three environment configurations:

- Discrete-action trading environment.
- Continuous target-exposure environment.
- Risk-adjusted continuous target-exposure environment.

### Portfolio configuration

| Parameter | Value |
|---|---:|
| Initial capital | $10,000 |
| Transaction cost | 0.1% |
| Position type | Long-only |
| Leverage | None |
| Short selling | Disabled |
| Share sizing | Fractional shares |

### Observation space

The model receives nine observations:

- Seven standardized market features.
- Current portfolio exposure.
- Current cash fraction.

### Action spaces

**Discrete environment**

The discrete environment supports:

- Hold.
- Target long position.
- Target cash position.

**Continuous environment**

The continuous environment outputs a target exposure between zero and one:

\[
a_t \in [0,1]
\]

This represents the desired fraction of portfolio equity allocated to the asset.

For example:

- `0.0` represents no market exposure.
- `0.5` represents 50% target exposure.
- `1.0` represents 100% target exposure.

### Reward function

The standard environment uses incremental log portfolio returns:

\[
r_t = \log\left(\frac{E_{t+1}}{E_t}\right)
\]

where \(E_t\) represents portfolio equity.

The risk-adjusted environment adds a rolling volatility penalty:

\[
r_t =
\log\left(\frac{E_{t+1}}{E_t}\right)
-
\lambda \sigma_t
\]

where:

- \(\sigma_t\) is rolling return volatility.
- \(\lambda\) controls the volatility penalty.

This provides an experimental way to examine the effect of incorporating a risk penalty into the reward function. It does not mean the policy directly optimizes the Sharpe ratio.

## 5. PPO training

The project uses Proximal Policy Optimization from Stable-Baselines3.

The baseline training configuration includes:

| Hyperparameter | Value |
|---|---:|
| Algorithm | PPO |
| Policy | MLP |
| Learning rate | 0.0003 |
| Batch size | 64 |
| Discount factor | 0.99 |
| GAE lambda | 0.95 |
| Clip range | 0.2 |
| Training timesteps | 100,000 |
| Device | CPU |

Training uses multiple random seeds to examine sensitivity to initialization and policy exploration.

The trained models and metadata are stored in the `artifacts/` directory.

## 6. Experiments and evaluation

The project investigates several PPO configurations rather than relying on a single training run.

### Experiment 1: Discrete-action PPO baseline

Evaluated a discrete-action PPO policy across five random seeds.

The results showed substantial seed sensitivity. Some policies remained in cash or traded infrequently, while others generated materially different portfolio returns and drawdowns.

This demonstrated why a single successful training seed should not be treated as evidence of a robust trading strategy.

### Experiment 2: Entropy regularization

Introduced entropy regularization to encourage additional policy exploration.

The experiment increased average returns in the evaluated sample but also increased trading activity and drawdowns.

The results did not establish a consistently superior policy.

### Experiment 3: Continuous target exposure

Replaced discrete actions with continuous target-exposure actions between zero and one.

This allowed the policy to choose fractional portfolio allocations.

Across five seeds, the experiment still showed considerable seed sensitivity, including several policies that maintained nearly zero exposure.

### Experiment 4: Risk-adjusted continuous PPO

Added a rolling volatility penalty to the continuous-action reward function.

The experiment produced modest improvements in aggregate risk-adjusted results compared with the previous continuous-action experiment, but it did not eliminate seed sensitivity.

The Experiment 4, seed 7 model was selected as the current inference demonstration model. This is a deployment choice, not a claim that it is the best or most robust strategy.

### Experiment 4 results

Evaluated on the existing chronological test period from October 19, 2022, through December 31, 2025.

| Metric | Five-seed mean | Five-seed median |
|---|---:|---:|
| Total return | 3.07% | 0.43% |
| Annualized Sharpe | 0.446 | 0.536 |
| Maximum drawdown | 1.11% | 0.82% |
| Average exposure | 0.30% | 0.41% |
| Number of trades | 7.0 | Not reported |

### Selected inference model: Experiment 4, seed 7

| Metric | Result |
|---|---:|
| Total return | 8.81% |
| Annualized Sharpe | 0.774 |
| Maximum drawdown | 1.31% |
| Number of trades | 13 |
| Average exposure | 0.46% |
| Training timesteps | 100,000 |
| Risk penalty | 0.1 |
| Transaction cost | 0.1% |

The selected model is stored at:

```text
artifacts/ppo_experiment_4/seed_7/ppo_trading.zip
```

Its metadata is stored alongside the model.

**Interpretation:** The selected seed produced a positive return in this evaluation, but the five-seed median return was only 0.43%. The low average exposure also matters when interpreting these results. These results should not be interpreted as evidence of a consistently profitable strategy.

### Walk-forward evaluation

An expanding-window walk-forward experiment evaluated PPO across calendar-year folds from 2022 through 2025, using five random seeds per fold.

Each fold used historical observations preceding its evaluation year for training and a separate calendar year for evaluation.

Across the 20 evaluated fold/seed combinations:

| Measurement | Result |
|---|---:|
| PPO outperformed buy-and-hold | 5 |
| Tied buy-and-hold | 2 |
| Underperformed buy-and-hold | 13 |
| Mean PPO return | 1.42% |
| Mean buy-and-hold return | 18.57% |
| Mean PPO maximum drawdown | 12.44% |
| Mean PPO annualized Sharpe | 0.234 |

The walk-forward results show that PPO did not consistently outperform the buy-and-hold benchmark.

The evaluation years had also been examined in earlier experiments, so these results should not be described as a completely untouched final test set.

### Evaluation metrics

The project calculates:

- Total return.
- Compound annual growth rate (CAGR).
- Annualized Sharpe ratio.
- Maximum drawdown.
- Number of trades.
- Final portfolio equity.

Buy-and-hold provides a simple benchmark for contextualizing the agent's performance.

Results are research observations, not predictions of future returns.

## 7. Model inference with FastAPI

The project includes a FastAPI service for serving predictions from the trained continuous-action PPO model.

The service is implemented in:

```text
src/rl_trading/api.py
src/rl_trading/predict.py
```

The API loads:

```text
artifacts/ppo_experiment_4/seed_7/ppo_trading.zip
data/processed/scaler.json
```

### Run locally

From the project root:

```bash
uvicorn rl_trading.api:app --host 127.0.0.1 --port 8000
```

### Health check

```bash
curl http://127.0.0.1:8000/health
```

A successful response:

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### API documentation

Interactive Swagger documentation is available at:

```text
http://127.0.0.1:8000/docs
```

### Prediction endpoint

```text
POST /predict
```

The endpoint accepts recent chronological OHLCV market observations and the current portfolio state.

Example request:

```json
{
  "market_data": [
    {
      "Date": "2026-11-20",
      "Open": 281,
      "High": 283,
      "Low": 279,
      "Close": 282,
      "Volume": 41000000
    },
    {
      "Date": "2026-11-21",
      "Open": 282,
      "High": 284,
      "Low": 280,
      "Close": 283,
      "Volume": 42000000
    }
  ],
  "cash": 10000,
  "shares": 0
}
```

The example is illustrative only. A valid prediction requires sufficient chronological OHLCV history for feature engineering.

The service:

1. Validates the incoming market data.
2. Calculates causal features.
3. Applies the saved training scaler.
4. Constructs the model observation using market features and portfolio state.
5. Loads and evaluates the PPO policy deterministically.
6. Returns the predicted target exposure.

Example response structure:

```json
{
  "date": "2026-11-24",
  "latest_close": 285,
  "portfolio_equity": 10000,
  "current_exposure": 0,
  "target_exposure": 0
}
```

The values above illustrate the response structure; they are not a performance claim.

The `target_exposure` value is a continuous allocation between zero and one. The service does not place orders, retrieve live prices, or connect to a brokerage.

## 8. Docker deployment

The inference service is containerized using Docker.

The Docker image includes:

- Python runtime.
- CPU-based PyTorch.
- Project dependencies.
- FastAPI application.
- Trained PPO model.
- Saved feature scaler.

### Build the image

After preparing the data and training the model:

```bash
docker build -t rl-trading-api .
```

### Start the container

```bash
docker run --rm -p 8000:8000 rl-trading-api
```

### Verify the service

In another terminal:

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### Open API documentation

```text
http://127.0.0.1:8000/docs
```

The Dockerfile copies the selected model and scaler into the image. Rebuild the image whenever the application code or inference artifacts change.

The image is configured for CPU inference and does not require a GPU.

## 9. Testing and continuous integration

Automated tests are implemented with pytest.

Run the test suite:

```bash
pytest -q
```

Run lint checks:

```bash
ruff check .
```

The tests cover important components of the system, including:

- Feature engineering and causal calculations.
- Gymnasium environment behavior.
- Portfolio accounting and transaction costs.
- Evaluation metrics.
- Prediction pipeline validation and output behavior.

GitHub Actions provides automated checks on repository updates and pull requests.

## 10. Reproducibility and engineering considerations

Several design decisions help make the experiments easier to inspect and reproduce.

| Design decision | Reason |
|---|---|
| Chronological data splitting | Preserves the temporal structure of financial data. |
| Train-only scaling | Prevents preprocessing leakage from the test period. |
| Shared feature implementation | Reduces training/inference inconsistencies. |
| Multiple random seeds | Measures sensitivity to model initialization and exploration. |
| Walk-forward evaluation | Examines performance across different calendar-year regimes. |
| Transaction costs | Introduces a basic trading friction assumption. |
| Buy-and-hold benchmark | Provides context for evaluating the policy. |
| Saved model metadata | Records important experiment configuration. |
| Docker packaging | Provides a reproducible inference runtime. |

## 11. Limitations and future improvements

This project is a research prototype. Several limitations remain.

### Trading simulation

- The environment uses simplified daily-bar execution assumptions.
- Market impact and bid/ask spreads are not modeled.
- Slippage is not modeled separately from the fixed transaction cost.
- The simulator uses fractional shares.
- Short selling and leverage are disabled.
- Corporate actions and dividend cash flows are not modeled as a complete brokerage ledger.

### Model generalization

- Experiments use one primary asset, AAPL.
- PPO results are sensitive to random seeds.
- The selected inference model is not established as a robust winner.
- Walk-forward evaluation did not consistently outperform buy-and-hold.
- Further testing across assets, market regimes, and genuinely untouched evaluation periods is necessary.

### Deployment

- The API is an inference demonstration, not an automated trading service.
- Authentication and production-grade authorization are not implemented.
- Live market-data integration is not implemented.
- Monitoring, model registry integration, and production artifact versioning remain future improvements.

### Potential future work

- Evaluate additional assets and market regimes.
- Expand walk-forward evaluation using untouched future periods.
- Investigate transaction-cost and slippage sensitivity.
- Compare PPO with non-RL allocation baselines.
- Add stronger risk constraints and portfolio-level evaluation.
- Add API authentication, structured logging, and monitoring.
- Introduce model and dataset versioning.

## 12. Resume project description

**Applied Reinforcement Learning Trading Research Pipeline**

Developed an end-to-end reinforcement learning research and inference system using PPO, Gymnasium, and Stable-Baselines3. Implemented causal financial feature engineering, leakage-controlled chronological data preparation, custom portfolio simulation environments, multi-seed and walk-forward evaluation, and a Dockerized FastAPI inference service.

Relevant engineering skills demonstrated:

- Applied machine learning.
- Reinforcement learning.
- Python software engineering.
- Time-series data processing.
- Model evaluation and experimentation.
- API development.
- Docker containerization.
- Automated testing and CI/CD.

## Disclaimer

This repository is intended for educational and research purposes only. It does not provide financial advice, investment recommendations, or a production-ready trading system. Backtested results are historical observations and do not guarantee future performance.
