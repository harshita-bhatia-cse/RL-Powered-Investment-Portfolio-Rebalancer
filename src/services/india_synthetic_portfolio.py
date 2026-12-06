"""Idempotent seven-session paper simulation on synthetic India data."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.india_daily_preprocessing import (
    IndiaChronologicalSplits,
    IndiaDailyDataset,
    IndiaFeatureScaler,
    load_indian_daily_dataset,
)
from src.data.india_stock_universe import INDIA_PPO_SYMBOLS
from src.data.india_synthetic_features import add_india_synthetic_features
from src.rl.environment.india_daily_portfolio_env import IndiaDailyPortfolioEnv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_ROOT = (
    PROJECT_ROOT / ".artifacts" / "india_synthetic_ppo" / "runs"
)
DEFAULT_SIMULATION_ROOT = (
    PROJECT_ROOT / "data" / "india_daily" / "synthetic" / "simulations"
)
DEFAULT_INITIAL_CAPITAL = 100_000.0
SESSION_COUNT = 7


class IndiaSyntheticPortfolioUnavailable(RuntimeError):
    """Raised when a valid synthetic PPO run is not available."""


class IndiaSyntheticPortfolioService:
    """Load a verified synthetic PPO artifact and produce cached paper runs."""

    def __init__(
        self,
        *,
        artifact_root: str | Path | None = None,
        simulation_root: str | Path | None = None,
        initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    ) -> None:
        if (
            isinstance(initial_capital, bool)
            or not math.isfinite(float(initial_capital))
            or float(initial_capital) <= 0
        ):
            raise ValueError("initial_capital must be finite and positive")
        self.artifact_root = Path(
            artifact_root or DEFAULT_ARTIFACT_ROOT
        ).expanduser().resolve()
        self.simulation_root = Path(
            simulation_root or DEFAULT_SIMULATION_ROOT
        ).expanduser().resolve()
        self.initial_capital = float(initial_capital)
        self._loaded_run: dict[str, Any] | None = None

    def run_seven_session_simulation(self) -> dict[str, Any]:
        run = self._load_latest_run()
        manifest = run["manifest"]
        dataset = run["dataset"]
        model = run["model"]
        symbols = tuple(dataset.symbols)
        if symbols != INDIA_PPO_SYMBOLS:
            raise IndiaSyntheticPortfolioUnavailable(
                "synthetic model data does not match the configured India universe"
            )
        if len(dataset.features) < SESSION_COUNT + 1:
            raise IndiaSyntheticPortfolioUnavailable(
                "at least eight generated feature sessions are required"
            )

        dates = tuple(dataset.features.index[-(SESSION_COUNT + 1):])
        selected_splits = replace(
            dataset.splits,
            test=(dates[0], dates[-1]),
        )
        window_dataset = replace(dataset, splits=selected_splits)
        environment_config = manifest.get("environment_configuration", {})
        transaction_cost_rate = float(
            environment_config.get("transaction_cost_rate", 0.001)
        )
        slippage_bps = float(environment_config.get("slippage_bps", 5.0))
        max_asset_weight = float(
            environment_config.get("max_asset_weight", 0.35)
        )
        min_cash_weight = float(
            environment_config.get("min_cash_weight", 0.02)
        )
        scaler = run["scaler"]

        def make_env() -> IndiaDailyPortfolioEnv:
            return IndiaDailyPortfolioEnv(
                window_dataset,
                partition="test",
                scaler=scaler,
                initial_capital=self.initial_capital,
                transaction_cost_rate=transaction_cost_rate,
                slippage_bps=slippage_bps,
                max_asset_weight=max_asset_weight,
                min_cash_weight=min_cash_weight,
            )

        key_source = "|".join((
            str(manifest["run_id"]),
            str(manifest["synthetic_dataset_id"]),
            str(manifest["model_sha256"]),
            f"{self.initial_capital:.2f}",
            dates[-1].strftime("%Y-%m-%d"),
        ))
        simulation_id = hashlib.sha256(key_source.encode("utf-8")).hexdigest()
        self.simulation_root.mkdir(parents=True, exist_ok=True)
        report_path = self.simulation_root / f"india_synthetic_{simulation_id}.json"
        if report_path.exists():
            return self._read_cached_report(report_path, simulation_id)

        ppo_env = make_env()
        observation, _ = ppo_env.reset(
            seed=int(manifest["random_seed"]),
            options={"start_date": dates[0]},
        )
        initial_nav = self.initial_capital
        ppo_sessions: list[dict[str, Any]] = []
        ppo_navs = [initial_nav]
        ppo_daily_returns: list[float] = []
        ppo_total_fees = 0.0
        ppo_total_slippage = 0.0
        ppo_turnover = 0.0
        terminated = False
        while not terminated:
            action, _ = model.predict(observation, deterministic=True)
            action = np.asarray(action, dtype=np.float32).reshape(-1)
            observation, _, terminated, truncated, info = ppo_env.step(action)
            if truncated:
                raise RuntimeError("seven-session PPO simulation was truncated")
            ppo_sessions.append(self._session_record(info, initial_nav))
            ppo_navs.append(float(info["nav"]))
            ppo_daily_returns.append(float(info["daily_return"]))
            ppo_total_fees += float(info["transaction_fees"])
            ppo_total_slippage += float(info["slippage_cost"])
            ppo_turnover += float(info["turnover"])
        ppo_env.close()
        if len(ppo_sessions) != SESSION_COUNT:
            raise RuntimeError(
                f"expected {SESSION_COUNT} PPO sessions, got {len(ppo_sessions)}"
            )

        equal_env = make_env()
        equal_observation, _ = equal_env.reset(
            seed=int(manifest["random_seed"]),
            options={"start_date": dates[0]},
        )
        _, equal_navs, equal_daily_returns, equal_costs = (
            self._run_equal_weight(equal_env, equal_observation, len(dates) - 1)
        )
        equal_env.close()
        buy_hold = self._run_buy_and_hold(
            dataset=dataset,
            dates=dates,
            transaction_cost_rate=transaction_cost_rate,
            slippage_bps=slippage_bps,
            min_cash_weight=min_cash_weight,
        )

        latest = ppo_sessions[-1]
        metrics = self._calculate_metrics(
            ppo_navs,
            ppo_daily_returns,
            total_fees=ppo_total_fees,
            total_slippage=ppo_total_slippage,
            turnover=ppo_turnover,
        )
        benchmarks = {
            "ppo": metrics,
            "equal_weight": self._calculate_metrics(
                equal_navs,
                equal_daily_returns,
                total_fees=equal_costs["fees"],
                total_slippage=equal_costs["slippage"],
                turnover=equal_costs["turnover"],
            ),
            "buy_and_hold": buy_hold["metrics"],
        }
        report = {
            "schema_version": 1,
            "simulation_id": simulation_id,
            "market": "India",
            "synthetic": True,
            "source_type": "india_synthetic",
            "disclaimer": (
                "Synthetic academic paper simulation only; generated prices are "
                "not actual NSE prices and are not investment advice."
            ),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model_run_id": manifest["run_id"],
            "synthetic_dataset_id": manifest["synthetic_dataset_id"],
            "random_seed": int(manifest["random_seed"]),
            "initial_capital": self.initial_capital,
            "currency": "INR",
            "symbols": list(INDIA_PPO_SYMBOLS),
            "simulation_date_range": {
                "start_date": ppo_sessions[0]["date"],
                "end_date": ppo_sessions[-1]["date"],
                "trading_sessions": SESSION_COUNT,
                "session_calendar": "generated synthetic weekday sessions",
            },
            "latest_portfolio": {
                "date": latest["date"],
                "weights": latest["allocations"],
                "holdings": latest["holdings"],
                "cash_balance": latest["cash_balance"],
                "nav": latest["nav"],
            },
            "sessions": ppo_sessions,
            "performance": {
                "ppo": metrics,
                "benchmarks": {
                    "equal_weight": benchmarks["equal_weight"],
                    "buy_and_hold": benchmarks["buy_and_hold"],
                },
                "comparison_period": {
                    "start_date": ppo_sessions[0]["date"],
                    "end_date": ppo_sessions[-1]["date"],
                    "initial_capital": self.initial_capital,
                    "transaction_cost_rate": transaction_cost_rate,
                    "slippage_bps": slippage_bps,
                },
            },
            "recommendations": self._recommendations(
                latest=latest,
                metrics=metrics,
                min_cash_weight=min_cash_weight,
                max_asset_weight=max_asset_weight,
            ),
        }
        try:
            with report_path.open("x", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
                handle.write("\n")
        except FileExistsError:
            return self._read_cached_report(report_path, simulation_id)
        report["report_path"] = str(report_path)
        return report

    def _load_latest_run(self) -> dict[str, Any]:
        if self._loaded_run is not None:
            return self._loaded_run
        manifest_paths = list(
            self.artifact_root.glob("*/model.manifest.json")
        )
        if not manifest_paths:
            raise IndiaSyntheticPortfolioUnavailable(
                "No trained India synthetic PPO artifact is installed. "
                "Run python -m src.rl.india_synthetic_training first."
            )
        candidates: list[tuple[str, dict[str, Any]]] = []
        for manifest_path in manifest_paths:
            try:
                candidate = json.loads(
                    manifest_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as error:
                raise IndiaSyntheticPortfolioUnavailable(
                    f"India synthetic PPO manifest is unreadable: {manifest_path.name}"
                ) from error
            timestamp = candidate.get("training_timestamp")
            if not isinstance(timestamp, str) or not timestamp.strip():
                raise IndiaSyntheticPortfolioUnavailable(
                    f"India synthetic PPO manifest has no training timestamp: {manifest_path.name}"
                )
            candidates.append((timestamp, candidate))
        _, training_manifest = max(
            candidates,
            key=lambda candidate: candidate[0],
        )
        if (
            training_manifest.get("synthetic_data") is not True
            or training_manifest.get("data_source") != "synthetic_generator"
            or tuple(training_manifest.get("symbol_universe", ())) != INDIA_PPO_SYMBOLS
        ):
            raise IndiaSyntheticPortfolioUnavailable(
                "The latest PPO artifact is not explicitly for the configured synthetic India universe."
            )
        model_path = Path(training_manifest.get("model_path", ""))
        if not model_path.is_file() or _sha256(model_path) != training_manifest.get("model_sha256"):
            raise IndiaSyntheticPortfolioUnavailable(
                "The latest India synthetic PPO model is missing or its hash does not match."
            )
        manifest_path = Path(training_manifest.get("synthetic_dataset_manifest", ""))
        csv_path = Path(training_manifest.get("synthetic_dataset_csv", ""))
        try:
            market_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise IndiaSyntheticPortfolioUnavailable(
                "The synthetic dataset manifest for the latest model is unavailable."
            ) from error
        if (
            market_manifest.get("synthetic_data") is not True
            or market_manifest.get("dataset_id")
            != training_manifest.get("synthetic_dataset_id")
            or _sha256(csv_path) != market_manifest.get("market_data_sha256")
        ):
            raise IndiaSyntheticPortfolioUnavailable(
                "Synthetic data provenance or integrity validation failed."
            )
        dataset = load_indian_daily_dataset(
            csv_path,
            manifest_json=manifest_path,
            symbols=INDIA_PPO_SYMBOLS,
        )
        dataset = add_india_synthetic_features(dataset)
        scaler_data = training_manifest.get("feature_scaler", {})
        scaler = IndiaFeatureScaler(
            feature_names=tuple(training_manifest.get("feature_names", ())),
            means=tuple(float(value) for value in scaler_data.get("means", ())),
            scales=tuple(float(value) for value in scaler_data.get("scales", ())),
        )
        if (
            tuple(dataset.features.columns) != scaler.feature_names
            or len(scaler.means) != dataset.features.shape[1]
            or len(scaler.scales) != dataset.features.shape[1]
        ):
            raise IndiaSyntheticPortfolioUnavailable(
                "The stored model feature scaler does not match the synthetic dataset."
            )
        try:
            from stable_baselines3 import PPO
        except ImportError as error:
            raise IndiaSyntheticPortfolioUnavailable(
                "Stable-Baselines3 is required to load the synthetic PPO model."
            ) from error
        try:
            model = PPO.load(str(model_path), device="cpu")
        except (OSError, ValueError, RuntimeError) as error:
            raise IndiaSyntheticPortfolioUnavailable(
                "The latest India synthetic PPO model could not be loaded."
            ) from error
        self._loaded_run = {
            "manifest": training_manifest,
            "dataset": dataset,
            "scaler": scaler,
            "model": model,
        }
        return self._loaded_run

    @staticmethod
    def _session_record(info: dict[str, Any], initial_nav: float) -> dict[str, Any]:
        return {
            "date": info["date"],
            "stock_prices": info["stock_prices"],
            "allocations": info["weights"],
            "holdings": info["holdings"],
            "cash_balance": float(info["cash"]),
            "nav": float(info["nav"]),
            "daily_return": float(info["daily_return"]),
            "cumulative_return": float(info["nav"]) / initial_nav - 1.0,
            "transaction_fees": float(info["transaction_fees"]),
            "slippage_cost": float(info["slippage_cost"]),
            "turnover": float(info["turnover"]),
            "transactions": info["transactions"],
        }

    def _run_equal_weight(
        self,
        environment: IndiaDailyPortfolioEnv,
        observation: np.ndarray,
        step_count: int,
    ) -> tuple[list[dict[str, Any]], list[float], list[float], dict[str, float]]:
        navs = [self.initial_capital]
        returns: list[float] = []
        sessions: list[dict[str, Any]] = []
        fees = 0.0
        slippage = 0.0
        turnover = 0.0
        action = np.ones(len(INDIA_PPO_SYMBOLS), dtype=np.float32)
        action = np.append(action, 0.0).astype(np.float32)
        for _ in range(step_count):
            observation, _, terminated, truncated, info = environment.step(action)
            if truncated:
                raise RuntimeError("equal-weight benchmark was truncated")
            sessions.append(self._session_record(info, self.initial_capital))
            navs.append(float(info["nav"]))
            returns.append(float(info["daily_return"]))
            fees += float(info["transaction_fees"])
            slippage += float(info["slippage_cost"])
            turnover += float(info["turnover"])
            if terminated:
                break
        return sessions, navs, returns, {
            "fees": fees,
            "slippage": slippage,
            "turnover": turnover,
        }

    def _run_buy_and_hold(
        self,
        *,
        dataset: IndiaDailyDataset,
        dates: tuple[pd.Timestamp, ...],
        transaction_cost_rate: float,
        slippage_bps: float,
        min_cash_weight: float,
    ) -> dict[str, Any]:
        slippage_rate = slippage_bps / 10_000.0
        investable = self.initial_capital * (1.0 - min_cash_weight)
        asset_budget = investable / len(INDIA_PPO_SYMBOLS)
        first_date = dates[1]
        open_prices = dataset.open_prices.loc[first_date].to_numpy(dtype=np.float64)
        shares = np.zeros(len(INDIA_PPO_SYMBOLS), dtype=np.float64)
        cash = self.initial_capital
        fees = 0.0
        slippage_cost = 0.0
        transactions = []
        for index, symbol in enumerate(INDIA_PPO_SYMBOLS):
            cost_per_share = open_prices[index] * (
                1.0 + slippage_rate
            ) * (1.0 + transaction_cost_rate)
            quantity = asset_budget / cost_per_share
            gross_value = quantity * open_prices[index]
            slip = gross_value * slippage_rate
            fee = (gross_value + slip) * transaction_cost_rate
            cash -= gross_value + slip + fee
            shares[index] = quantity
            fees += fee
            slippage_cost += slip
            transactions.append({
                "symbol": symbol,
                "side": "BUY",
                "quantity": float(quantity),
                "execution_price": float(open_prices[index] * (1.0 + slippage_rate)),
                "gross_value": float(gross_value),
                "transaction_fee": float(fee),
                "slippage_cost": float(slip),
            })
        if cash < -1e-8:
            raise RuntimeError("buy-and-hold benchmark produced negative cash")
        cash = max(cash, 0.0)
        navs = [self.initial_capital]
        daily_returns: list[float] = []
        sessions = []
        turnover = investable / self.initial_capital
        previous_nav = self.initial_capital
        for position, timestamp in enumerate(dates[1:]):
            closes = dataset.close_prices.loc[timestamp].to_numpy(dtype=np.float64)
            nav = float(np.dot(shares, closes) + cash)
            daily_return = nav / previous_nav - 1.0
            previous_nav = nav
            navs.append(nav)
            daily_returns.append(daily_return)
            asset_values = shares * closes
            weights = {
                **{
                    symbol: float(asset_values[index] / nav)
                    for index, symbol in enumerate(INDIA_PPO_SYMBOLS)
                },
                "CASH": float(cash / nav),
            }
            sessions.append({
                "date": timestamp.strftime("%Y-%m-%d"),
                "stock_prices": {
                    symbol: float(closes[index])
                    for index, symbol in enumerate(INDIA_PPO_SYMBOLS)
                },
                "allocations": weights,
                "holdings": {
                    symbol: float(shares[index])
                    for index, symbol in enumerate(INDIA_PPO_SYMBOLS)
                },
                "cash_balance": cash,
                "nav": nav,
                "daily_return": daily_return,
                "cumulative_return": nav / self.initial_capital - 1.0,
                "transactions": transactions if position == 0 else [],
            })
        metrics = self._calculate_metrics(
            navs,
            daily_returns,
            total_fees=fees,
            total_slippage=slippage_cost,
            turnover=turnover,
        )
        return {"sessions": sessions, "metrics": metrics}

    @staticmethod
    def _calculate_metrics(
        navs: list[float],
        daily_returns: list[float],
        *,
        total_fees: float,
        total_slippage: float,
        turnover: float,
    ) -> dict[str, float | int | None]:
        values = np.asarray(navs, dtype=np.float64)
        returns = np.asarray(daily_returns, dtype=np.float64)
        if len(values) < 2 or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("performance metrics require finite positive NAV history")
        total_return = float(values[-1] / values[0] - 1.0)
        periods = len(returns)
        annualized_return = float(
            (values[-1] / values[0]) ** (252.0 / periods) - 1.0
        )
        volatility = (
            float(np.std(returns, ddof=1) * np.sqrt(252.0))
            if periods > 1
            else 0.0
        )
        return_std = float(np.std(returns, ddof=1)) if periods > 1 else 0.0
        sharpe = (
            float(np.mean(returns) / return_std * np.sqrt(252.0))
            if return_std > 0.0
            else None
        )
        drawdowns = values / np.maximum.accumulate(values) - 1.0
        return {
            "session_count": periods,
            "total_return": total_return,
            "annualized_return": annualized_return,
            "annualized_volatility": volatility,
            "sharpe_ratio": sharpe,
            "maximum_drawdown": float(np.min(drawdowns)),
            "transaction_fees": float(total_fees),
            "slippage_cost": float(total_slippage),
            "total_transaction_costs": float(total_fees + total_slippage),
            "portfolio_turnover": float(turnover),
            "final_portfolio_value": float(values[-1]),
        }

    @staticmethod
    def _recommendations(
        *,
        latest: dict[str, Any],
        metrics: dict[str, float | int | None],
        min_cash_weight: float,
        max_asset_weight: float,
    ) -> list[dict[str, Any]]:
        date_text = str(latest["date"])
        weights = latest["allocations"]
        stock_weights = {
            symbol: float(weights[symbol]) for symbol in INDIA_PPO_SYMBOLS
        }
        largest_symbol = max(stock_weights, key=stock_weights.get)
        recommendations: list[dict[str, Any]] = []
        if stock_weights[largest_symbol] >= max_asset_weight * 0.85:
            recommendations.append({
                "recommendation": "Review allocation concentration.",
                "supporting_metric": {
                    "symbol": largest_symbol,
                    "weight": stock_weights[largest_symbol],
                    "configured_maximum": max_asset_weight,
                },
                "reason": "The largest simulated stock weight is close to its configured cap.",
                "relevant_portfolio": largest_symbol,
                "simulation_date": date_text,
            })
        cash_weight = float(weights["CASH"])
        if cash_weight < min_cash_weight:
            recommendations.append({
                "recommendation": "Review the simulated cash reserve.",
                "supporting_metric": {
                    "cash_weight": cash_weight,
                    "configured_minimum": min_cash_weight,
                },
                "reason": "The current simulated cash weight is below its configured minimum.",
                "relevant_portfolio": "CASH",
                "simulation_date": date_text,
            })
        volatility = metrics["annualized_volatility"]
        if isinstance(volatility, (int, float)) and volatility >= 0.25:
            recommendations.append({
                "recommendation": "Review recent simulated portfolio volatility.",
                "supporting_metric": {
                    "annualized_volatility": float(volatility),
                    "threshold": 0.25,
                },
                "reason": "Annualized volatility in the seven-session synthetic window is high.",
                "relevant_portfolio": "PORTFOLIO",
                "simulation_date": date_text,
            })
        if not recommendations:
            recommendations.append({
                "recommendation": "Maintain the current simulated allocation for review.",
                "supporting_metric": {
                    "total_return": metrics["total_return"],
                    "cash_weight": cash_weight,
                },
                "reason": "No configured concentration, cash-reserve, or volatility threshold was crossed.",
                "relevant_portfolio": "PORTFOLIO",
                "simulation_date": date_text,
            })
        return recommendations

    @staticmethod
    def _read_cached_report(
        report_path: Path,
        simulation_id: str,
    ) -> dict[str, Any]:
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError("cached synthetic simulation report is unreadable") from error
        if report.get("simulation_id") != simulation_id or report.get("synthetic") is not True:
            raise RuntimeError("cached synthetic simulation report failed identity validation")
        report["report_path"] = str(report_path)
        return report


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
