"""Read-only API routes for local Indian market data."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

from src.analytics import (
    calculate_portfolio_metrics,
    calculate_risk_metrics,
    validate_weights,
)
from src.data.india_daily_preprocessing import load_indian_daily_dataset
from src.data.india_market_data_service import (
    IndiaMarketDataError,
    IndiaMarketDataService,
    IndiaMarketRangeError,
    IndiaMarketSymbolError,
)
from src.rl.environment.india_daily_portfolio_env import IndiaDailyPortfolioEnv


router = APIRouter(prefix="/api/india", tags=["India market"])


def get_india_market_service() -> IndiaMarketDataService:
    return IndiaMarketDataService()


def _service_error(error: IndiaMarketDataError) -> HTTPException:
    if isinstance(error, IndiaMarketSymbolError):
        return HTTPException(status_code=404, detail=str(error))
    if isinstance(error, IndiaMarketRangeError):
        return HTTPException(status_code=422, detail=str(error))
    return HTTPException(status_code=503, detail=str(error))


@router.get("/status")
def india_market_status() -> dict[str, Any]:
    try:
        return get_india_market_service().market_status()
    except IndiaMarketDataError as error:
        raise _service_error(error) from error


@router.get("/symbols")
def india_market_symbols() -> dict[str, Any]:
    try:
        status = get_india_market_service().market_status()
    except IndiaMarketDataError as error:
        raise _service_error(error) from error
    return {
        "market": "India",
        "available": status["available"],
        "symbols": status["symbols"] if status["available"] else [],
        "validation": status["validation"],
    }


@router.get("/validation")
def india_market_validation() -> dict[str, Any]:
    try:
        status = get_india_market_service().market_status()
    except IndiaMarketDataError as error:
        raise _service_error(error) from error
    return {
        "valid": status["validation"]["valid"],
        "training_ready": status["training_ready"],
        "validation": status["validation"],
        "provenance": status["provenance"],
    }


@router.get("/prices")
def india_historical_prices(
    symbol: str = Query(min_length=1),
    start_date: date = Query(),
    end_date: date = Query(),
) -> dict[str, Any]:
    try:
        rows = get_india_market_service().historical_prices(
            symbol,
            start_date,
            end_date,
        )
    except IndiaMarketDataError as error:
        raise _service_error(error) from error
    return {
        "market": "India",
        "currency": "INR",
        "symbol": symbol.strip().upper(),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "row_count": len(rows),
        "prices": rows,
    }


@router.get("/fundamentals")
def india_fundamentals(symbol: str | None = Query(default=None)) -> dict[str, Any]:
    try:
        return get_india_market_service().fundamentals(symbol)
    except IndiaMarketDataError as error:
        raise _service_error(error) from error


class IndiaPortfolioAnalyticsRequest(BaseModel):
    symbols: list[str] = Field(min_length=1)
    weights: dict[str, float]
    start_date: date
    end_date: date
    initial_investment: float = Field(default=100000.0, gt=0)

    @model_validator(mode="after")
    def validate_request(self) -> "IndiaPortfolioAnalyticsRequest":
        self.symbols = [symbol.strip().upper() for symbol in self.symbols]
        if any(not symbol for symbol in self.symbols):
            raise ValueError("symbols must not contain empty values")
        if len(set(self.symbols)) != len(self.symbols):
            raise ValueError("symbols must be unique")
        if self.start_date >= self.end_date:
            raise ValueError("start_date must be before end_date")
        self.weights = {
            str(symbol).strip().upper(): weight
            for symbol, weight in self.weights.items()
        }
        self.weights = validate_weights(self.weights)
        if set(self.weights) != set(self.symbols):
            raise ValueError("symbols and weights must contain the same assets")
        return self


@router.post("/portfolio/analytics")
def india_portfolio_analytics(
    request: IndiaPortfolioAnalyticsRequest,
) -> dict[str, Any]:
    try:
        prices = get_india_market_service().portfolio_prices(
            request.symbols,
            request.start_date,
            request.end_date,
        )
    except IndiaMarketDataError as error:
        raise _service_error(error) from error
    if len(prices) < 3:
        raise HTTPException(
            status_code=422,
            detail=(
                "At least three common price observations are required for "
                "India portfolio analytics"
            ),
        )

    returns = prices.pct_change(fill_method=None).dropna(how="any")
    if len(returns) < 2:
        raise HTTPException(
            status_code=422,
            detail="Insufficient common India price history for portfolio analytics",
        )
    performance = calculate_portfolio_metrics(
        returns,
        request.weights,
        initial_investment=request.initial_investment,
    )
    risk = calculate_risk_metrics(performance["daily_returns"])
    values = performance["portfolio_values"]
    return {
        "market": "India",
        "source_type": "local_validated_csv",
        "currency": "INR",
        "symbols": request.symbols,
        "weights": request.weights,
        "observation_count": int(len(prices)),
        "return_observation_count": int(len(returns)),
        "price_basis": "Adjusted Close",
        "adjustment_methodology": (
            "As recorded in the India market manifest; corporate-action "
            "completeness is unverified."
        ),
        "performance": {
            "initial_investment": performance["initial_investment"],
            "current_value": performance["current_value"],
            "total_return": performance["total_return"],
            "annualized_return": performance["annualized_return"],
        },
        "risk": risk,
        "portfolio_values": [
            {"date": timestamp.strftime("%Y-%m-%d"), "value": float(value)}
            for timestamp, value in values.items()
        ],
    }


@router.get("/portfolio/backtest/status")
def india_backtest_status() -> dict[str, Any]:
    try:
        service = get_india_market_service()
        status = service.market_status()
    except IndiaMarketDataError as error:
        raise _service_error(error) from error
    if not status["training_ready"]:
        return {
            "available": False,
            "training_ready": False,
            "source_type": "india_historical_csv",
            "message": (
                "India environment backtesting is unavailable until the local "
                "dataset is training-ready. The current manifest is not approved; "
                "no saved synthetic PPO model is used for India."
            ),
        }
    try:
        _prepare_india_backtest(service, status)
    except ValueError as error:
        return {
            "available": False,
            "training_ready": True,
            "source_type": "india_historical_csv",
            "message": f"India data passed provenance checks but cannot be backtested: {error}",
        }
    return {
        "available": True,
        "training_ready": True,
        "source_type": "india_historical_csv",
        "message": (
            "The India environment can run a deterministic equal-weight baseline "
            "on the held-out test split. No PPO model or training is used."
        ),
    }


class IndiaPortfolioBacktestRequest(BaseModel):
    initial_capital: float = Field(default=100000.0, gt=0)


def _prepare_india_backtest(
    service: IndiaMarketDataService,
    market_status: dict[str, Any] | None = None,
    initial_capital: float = 100000.0,
) -> tuple[IndiaDailyPortfolioEnv, dict[str, Any]]:
    status = market_status or service.market_status()
    if not status["training_ready"]:
        raise ValueError("the India market manifest is not training-ready")
    symbols = [item["symbol"] for item in status["symbols"]]
    dataset = load_indian_daily_dataset(
        service.validated_csv,
        manifest_json=service.market_manifest,
        symbols=symbols,
    )
    train_env = IndiaDailyPortfolioEnv(dataset, partition="train")
    test_env = IndiaDailyPortfolioEnv(
        dataset,
        partition="test",
        scaler=train_env.scaler,
        initial_capital=initial_capital,
    )
    return test_env, status


@router.post("/portfolio/backtest")
def india_portfolio_backtest(
    request: IndiaPortfolioBacktestRequest,
) -> dict[str, Any]:
    service = get_india_market_service()
    try:
        status = service.market_status()
    except IndiaMarketDataError as error:
        raise _service_error(error) from error
    if not status["training_ready"]:
        raise HTTPException(
            status_code=409,
            detail=(
                "India environment backtesting requires validated, approved "
                "historical data. The current manifest is not training-ready."
            ),
        )
    try:
        env, _ = _prepare_india_backtest(
            service,
            status,
            initial_capital=request.initial_capital,
        )
        observation, initial_info = env.reset(seed=0)
        del observation
        values = [{
            "date": initial_info["date"],
            "value": float(request.initial_capital),
        }]
        total_transaction_cost = 0.0
        steps = 0
        action = np.ones(env.action_space.shape, dtype=np.float32)
        terminated = False
        while not terminated:
            _, _, terminated, truncated, info = env.step(action)
            if truncated:
                raise ValueError("India backtest was unexpectedly truncated")
            values.append({"date": info["date"], "value": float(info["nav"])})
            total_transaction_cost += float(info["total_transaction_cost"])
            steps += 1
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=f"India data cannot be used for environment backtesting: {error}",
        ) from error

    ending_value = values[-1]["value"]
    return {
        "market": "India",
        "source_type": "india_historical_csv",
        "synthetic": False,
        "strategy": "equal_weight_asset_and_cash_baseline",
        "trained_agent_used": False,
        "training_performed": False,
        "partition": "test",
        "symbols": list(env.dataset.symbols),
        "initial_capital": float(request.initial_capital),
        "ending_value": ending_value,
        "total_return": ending_value / request.initial_capital - 1.0,
        "steps": steps,
        "total_transaction_cost": total_transaction_cost,
        "portfolio_values": values,
    }
