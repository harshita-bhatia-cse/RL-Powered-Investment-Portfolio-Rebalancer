"""Causal feature engineering for explicitly synthetic India datasets."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from src.data.india_daily_preprocessing import IndiaDailyDataset


def add_india_synthetic_features(dataset: IndiaDailyDataset) -> IndiaDailyDataset:
    """Add lagged return, volatility, momentum, moving-average and correlation features."""
    if (
        dataset.manifest.get("synthetic_data") is not True
        or dataset.manifest.get("data_source") != "synthetic_generator"
    ):
        raise ValueError("synthetic features require an explicitly synthetic dataset")
    if len(dataset.returns) < 22:
        raise ValueError("at least 22 return observations are required for synthetic features")

    returns = dataset.returns.loc[:, list(dataset.symbols)].astype(np.float64)
    prices = dataset.adjusted_close_prices.loc[:, list(dataset.symbols)].astype(np.float64)
    pair_names = [
        (left, right)
        for left_index, left in enumerate(dataset.symbols)
        for right in dataset.symbols[left_index + 1:]
    ]
    columns = [
        f"{symbol}_{feature}"
        for symbol in dataset.symbols
        for feature in (
            "return_1",
            "log_return_1",
            "volatility_21",
            "momentum_5",
            "momentum_20",
            "sma_ratio_5",
            "sma_ratio_20",
        )
    ] + [f"correlation_21_{left}_{right}" for left, right in pair_names]

    rows: list[list[float]] = []
    feature_dates: list[pd.Timestamp] = []
    for position in range(21, len(returns)):
        history = returns.iloc[position - 21:position]
        previous_date = returns.index[position - 1]
        row: list[float] = []
        for symbol in dataset.symbols:
            asset_history = history[symbol]
            close_history = prices.loc[:previous_date, symbol]
            previous_close = float(close_history.iloc[-1])
            momentum_5 = float(np.prod(1.0 + asset_history.iloc[-5:]) - 1.0)
            momentum_20 = float(np.prod(1.0 + asset_history.iloc[-20:]) - 1.0)
            row.extend((
                float(asset_history.iloc[-1]),
                float(np.log1p(asset_history.iloc[-1])),
                float(asset_history.std(ddof=0)),
                momentum_5,
                momentum_20,
                previous_close / float(close_history.iloc[-5:].mean()) - 1.0,
                previous_close / float(close_history.iloc[-20:].mean()) - 1.0,
            ))
        correlation_matrix = history.corr().to_numpy(dtype=np.float64)
        for left_index, right_index in (
            (i, j)
            for i in range(len(dataset.symbols))
            for j in range(i + 1, len(dataset.symbols))
        ):
            correlation = float(correlation_matrix[left_index, right_index])
            row.append(correlation if np.isfinite(correlation) else 0.0)
        if not np.isfinite(row).all():
            raise ValueError("synthetic feature calculation produced non-finite values")
        rows.append(row)
        feature_dates.append(pd.Timestamp(returns.index[position]))

    features = pd.DataFrame(
        rows,
        index=pd.DatetimeIndex(feature_dates),
        columns=columns,
    )
    if not features.index.is_monotonic_increasing or features.index.has_duplicates:
        raise ValueError("synthetic feature dates must be unique and chronological")
    return replace(dataset, features=features, dates=tuple(features.index))
