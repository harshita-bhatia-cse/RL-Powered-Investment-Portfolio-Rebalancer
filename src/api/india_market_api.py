"""Read-only API routes for local Indian market data."""

from __future__ import annotations

import os
import logging
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field, model_validator

from src.analytics import (
    calculate_portfolio_metrics,
    calculate_risk_metrics,
    validate_weights,
)
from src.data.india_daily_preprocessing import load_indian_daily_dataset
from src.data.india_latest_market_data import (
    IndiaMarketDataPermissionError,
    IndiaMarketProviderCompatibilityError,
    fetch_latest_india_market_data,
)
from src.data.india_market_data_service import (
    IndiaMarketDataError,
    IndiaMarketDataService,
    IndiaMarketRangeError,
    IndiaMarketSymbolError,
)
from src.data.india_market_provider import (
    IndiaProviderError,
    IndiaProviderRateLimitError,
    create_india_market_provider,
)
from src.data.india_stock_universe import INDIA_PPO_SYMBOLS
from src.data.india_synthetic_market import load_latest_india_synthetic_market_data
from src.rl.environment.india_daily_portfolio_env import IndiaDailyPortfolioEnv
from src.services.india_synthetic_portfolio import (
    IndiaSyntheticPortfolioService,
    IndiaSyntheticPortfolioUnavailable,
)


router = APIRouter(prefix="/api/india", tags=["India market"])
logger = logging.getLogger(__name__)


def get_india_market_service() -> IndiaMarketDataService:
    return IndiaMarketDataService()


def _service_error(error: IndiaMarketDataError) -> HTTPException:
    if isinstance(error, IndiaMarketSymbolError):
        return HTTPException(status_code=404, detail=str(error))
    if isinstance(error, IndiaMarketRangeError):
        return HTTPException(status_code=422, detail=str(error))
    return HTTPException(status_code=503, detail=str(error))


def _synthetic_service_error(error: Exception) -> HTTPException:
    logger.warning(
        "India synthetic API request failed (%s)",
        type(error).__name__,
    )
    if isinstance(error, IndiaSyntheticPortfolioUnavailable):
        return HTTPException(status_code=503, detail=str(error))
    if isinstance(error, FileNotFoundError):
        return HTTPException(status_code=503, detail=str(error))
    if isinstance(error, ValueError):
        return HTTPException(status_code=422, detail=str(error))
    if isinstance(error, OSError):
        return HTTPException(
            status_code=500,
            detail="Synthetic India data or simulation storage is unavailable.",
        )
    raise error


def _get_synthetic_portfolio_service(
    request: Request,
    *,
    initial_capital: float = 100_000.0,
) -> IndiaSyntheticPortfolioService:
    app_state = request.app.state
    existing = getattr(app_state, "india_synthetic_portfolio_service", None)
    if existing is not None and existing.initial_capital == float(initial_capital):
        return existing
    services = getattr(
        app_state,
        "india_synthetic_portfolio_services",
        None,
    )
    if services is None:
        services = {}
        app_state.india_synthetic_portfolio_services = services
    service_key = float(initial_capital)
    if service_key not in services:
        services[service_key] = IndiaSyntheticPortfolioService(
            artifact_root=getattr(
                app_state,
                "india_synthetic_ppo_artifact_root",
                None,
            ),
            simulation_root=getattr(
                app_state,
                "india_synthetic_simulation_root",
                None,
            ),
            initial_capital=initial_capital,
        )
    return services[service_key]


class IndiaSyntheticSimulationRequest(BaseModel):
    initial_capital: float = Field(
        default=100_000.0,
        gt=0,
        allow_inf_nan=False,
    )

    model_config = {"extra": "forbid"}


class IndiaSyntheticLatestMarketDataResponse(BaseModel):
    market: Literal["India"]
    synthetic: Literal[True]
    source_type: Literal["india_synthetic"]
    data_source: Literal["synthetic_generator"]
    disclaimer: str
    symbols: list[str]
    latest_available_trading_date: date
    date_range: dict[str, Any]
    data: list[dict[str, Any]]
    provenance: dict[str, Any]


class IndiaSyntheticSimulationResponse(BaseModel):
    schema_version: int
    simulation_id: str
    market: Literal["India"]
    synthetic: Literal[True]
    source_type: Literal["india_synthetic"]
    disclaimer: str
    created_at: str
    model_run_id: str
    synthetic_dataset_id: str
    random_seed: int
    initial_capital: float
    currency: Literal["INR"]
    symbols: list[str]
    simulation_date_range: dict[str, Any]
    latest_portfolio: dict[str, Any]
    sessions: list[dict[str, Any]]
    performance: dict[str, Any]
    recommendations: list[dict[str, Any]]
    report_path: str


@router.get("/status")
def india_market_status() -> dict[str, Any]:
    try:
        return get_india_market_service().market_status()
    except IndiaMarketDataError as error:
        raise _service_error(error) from error


@router.get(
    "/market-data/latest",
    response_model=IndiaSyntheticLatestMarketDataResponse,
)
def india_latest_synthetic_market_data(request: Request) -> dict[str, Any]:
    """Return generated synthetic sessions; never calls an external provider."""
    try:
        return load_latest_india_synthetic_market_data(
            output_root=getattr(
                request.app.state,
                "india_synthetic_data_root",
                None,
            ),
            sessions=7,
        )
    except (FileNotFoundError, OSError, ValueError) as error:
        raise _synthetic_service_error(error) from error


@router.get("/market-data/provider-latest")
def india_provider_latest_market_data(request: Request) -> dict[str, Any]:
    """Fetch a permission-gated, versioned seven-calendar-day market snapshot."""
    app_state = request.app.state
    permission_status = getattr(
        app_state,
        "india_latest_market_permission_status",
        os.environ.get("INDIA_DATA_LICENSE_STATUS", "unverified"),
    )
    permission_evidence = getattr(
        app_state,
        "india_latest_market_permission_evidence_reference",
        os.environ.get("INDIA_DATA_PERMISSION_EVIDENCE_REFERENCE", ""),
    )
    fetch_setting = getattr(
        app_state,
        "india_latest_market_fetch_enabled",
        os.environ.get("INDIA_LATEST_DATA_FETCH_ENABLED", "false"),
    )
    fetch_enabled = (
        fetch_setting is True
        or str(fetch_setting).strip().lower() in ("1", "true", "yes")
    )
    if (
        str(permission_status).strip().lower() != "approved"
        or not str(permission_evidence).strip()
        or not fetch_enabled
    ):
        raise HTTPException(
            status_code=503,
            detail={
                "code": "india_market_data_permission_required",
                "message": (
                    "India market data retrieval is disabled until data-use "
                    "permission is explicitly approved, evidenced, and enabled."
                ),
                "permission_status": str(permission_status).strip().lower(),
            },
        )

    provider = getattr(app_state, "india_daily_market_provider", None)
    if provider is None:
        try:
            provider = create_india_market_provider()
        except (IndiaProviderError, ValueError) as error:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "india_market_provider_unavailable",
                    "message": "The configured India market provider is unavailable.",
                    "error_type": type(error).__name__,
                },
            ) from error

    try:
        return fetch_latest_india_market_data(
            provider=provider,
            permission_status=str(permission_status),
            permission_evidence_reference=str(permission_evidence),
            fetch_enabled=fetch_enabled,
            storage_root=getattr(
                app_state,
                "india_latest_market_storage_root",
                None,
            ),
        )
    except IndiaMarketDataPermissionError as error:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "india_market_data_permission_required",
                "message": str(error),
            },
        ) from error
    except IndiaMarketProviderCompatibilityError as error:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "india_market_provider_unsupported",
                "message": str(error),
            },
        ) from error
    except IndiaProviderRateLimitError as error:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "india_market_provider_rate_limited",
                "message": "The configured India market provider rate-limited the request.",
            },
        ) from error
    except IndiaProviderError as error:
        raise HTTPException(
            status_code=502,
            detail={
                "code": "india_market_provider_error",
                "message": (
                    "The India market provider request or response failed; "
                    "provider details are withheld."
                ),
                "error_type": type(error).__name__,
            },
        ) from error
    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail={
                "code": "india_market_storage_error",
                "message": "The India market-data snapshot could not be stored.",
                "error_type": type(error).__name__,
            },
        ) from error


@router.get("/portfolio")
def india_synthetic_portfolio(request: Request) -> dict[str, Any]:
    try:
        report = _get_synthetic_portfolio_service(
            request,
        ).run_seven_session_simulation()
    except (IndiaSyntheticPortfolioUnavailable, OSError, ValueError) as error:
        raise _synthetic_service_error(error) from error
    return {
        "market": report["market"],
        "synthetic": report["synthetic"],
        "disclaimer": report["disclaimer"],
        "simulation_id": report["simulation_id"],
        "initial_capital": report["initial_capital"],
        "latest_portfolio": report["latest_portfolio"],
    }


@router.get("/portfolio/performance")
def india_synthetic_portfolio_performance(request: Request) -> dict[str, Any]:
    try:
        report = _get_synthetic_portfolio_service(
            request,
        ).run_seven_session_simulation()
    except (IndiaSyntheticPortfolioUnavailable, OSError, ValueError) as error:
        raise _synthetic_service_error(error) from error
    return {
        "market": report["market"],
        "synthetic": report["synthetic"],
        "disclaimer": report["disclaimer"],
        "simulation_date_range": report["simulation_date_range"],
        "performance": report["performance"],
    }


@router.get("/portfolio/history")
def india_synthetic_portfolio_history(request: Request) -> dict[str, Any]:
    try:
        report = _get_synthetic_portfolio_service(
            request,
        ).run_seven_session_simulation()
    except (IndiaSyntheticPortfolioUnavailable, OSError, ValueError) as error:
        raise _synthetic_service_error(error) from error
    return {
        "market": report["market"],
        "synthetic": report["synthetic"],
        "simulation_id": report["simulation_id"],
        "simulation_date_range": report["simulation_date_range"],
        "sessions": report["sessions"],
    }


@router.get("/recommendations")
def india_synthetic_recommendations(request: Request) -> dict[str, Any]:
    try:
        report = _get_synthetic_portfolio_service(
            request,
        ).run_seven_session_simulation()
    except (IndiaSyntheticPortfolioUnavailable, OSError, ValueError) as error:
        raise _synthetic_service_error(error) from error
    return {
        "market": report["market"],
        "synthetic": report["synthetic"],
        "disclaimer": report["disclaimer"],
        "simulation_date_range": report["simulation_date_range"],
        "recommendations": report["recommendations"],
    }


@router.post(
    "/simulation/run",
    response_model=IndiaSyntheticSimulationResponse,
)
def run_india_synthetic_simulation(
    request: Request,
    payload: IndiaSyntheticSimulationRequest | None = None,
) -> dict[str, Any]:
    try:
        return _get_synthetic_portfolio_service(
            request,
            initial_capital=(
                payload.initial_capital
                if payload is not None
                else 100_000.0
            ),
        ).run_seven_session_simulation()
    except (IndiaSyntheticPortfolioUnavailable, OSError, ValueError) as error:
        raise _synthetic_service_error(error) from error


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
    dataset = load_indian_daily_dataset(
        service.validated_csv,
        manifest_json=service.market_manifest,
        symbols=INDIA_PPO_SYMBOLS,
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
