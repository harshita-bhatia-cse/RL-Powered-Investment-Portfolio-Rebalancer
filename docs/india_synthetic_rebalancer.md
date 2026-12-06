# India Synthetic Portfolio Rebalancer

This workflow generates a reproducible synthetic daily OHLCV dataset for the
configured six-stock India universe, trains the existing India PPO environment
on that generated dataset, and exposes a deterministic seven-session paper
simulation through the existing FastAPI application.

Generated prices are illustrative only. They are not actual NSE data, do not
use a real exchange holiday calendar, and must not be presented as historical
market performance or as investment advice. The synthetic series assumes no
corporate actions; its `Adjusted Close` field equals its synthetic `Close` by
design. This assumption does not change historical data validation or
historical PPO readiness.

## Local preparation

From the repository root in PowerShell, generate five years of weekday-session
data using seed 42, then train the India PPO model for 4,096 timesteps:

```powershell
.\.venv\Scripts\python.exe -m src.rl.india_synthetic_training --seed 42 --timesteps 4096
```

Optional switches are `--sessions`, `--end-date`, `--seed`, and `--timesteps`.
The generated CSV and manifest are written to a new directory under
`data/india_daily/synthetic/runs/`. PPO model artifacts are written separately
to a new directory under `.artifacts/india_synthetic_ppo/runs/`. Runs are
never overwritten. Running the command again creates a new run.

To run the backend locally:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.analytics_api:app --host 127.0.0.1 --port 8000
```

The existing `/api/status` endpoint is the health check. Synthetic endpoints
return an unavailable response until a valid generated dataset or PPO artifact
exists; application startup does not generate data, train a model, or fetch
market data.

## India synthetic API

- `GET /api/india/market-data/latest`: latest seven generated weekday sessions.
- `GET /api/india/portfolio`: latest PPO portfolio snapshot.
- `GET /api/india/portfolio/performance`: PPO and baseline performance metrics.
- `GET /api/india/portfolio/history`: seven session-by-session records.
- `GET /api/india/recommendations`: rule-based explanations derived from metrics.
- `POST /api/india/simulation/run`: run or return the cached seven-session
  simulation. Optional JSON body: `{"initial_capital": 100000}`.

The simulation report is cached by model run, dataset, capital, and end date.
Repeated requests with the same inputs return the same transaction history
instead of re-investing or charging the virtual portfolio again. A new model,
dataset, capital amount, or session window has a separate simulation identity.
Simulation cache files are stored under
`data/india_daily/synthetic/simulations/`.

The PPO environment enforces a six-stock-plus-cash action, a per-stock maximum
weight, a minimum cash reserve, transaction fees, and slippage. Comparisons use
the same seven-session generated window and starting capital for PPO,
rebalanced equal-weight, and buy-and-hold portfolios.

## Render

The root `render.yaml` uses the existing FastAPI application import path,
installs the repository's declared dependencies, prepares a seeded synthetic
dataset/model during the build, and starts Uvicorn using Render's `PORT`.
Render deployment has not been performed or verified.

The ordinary Render filesystem may be ephemeral. The build prepares data and a
model inside the deployment image; runtime simulation reports are reproducible
and can be regenerated after a restart. No brokerage, external market-data
provider, API key, or persistent disk is required by this synthetic workflow.
Training during a Render build can increase build time; a separately prepared
artifact may be used only if it is included in that deployable image and its
manifest/hash checks pass.
