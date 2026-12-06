"""Reproducible India synthetic-data generation and PPO training workflow."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from src.data.india_daily_preprocessing import (
    IndiaDailyDataset,
    IndiaFeatureScaler,
    load_indian_daily_dataset,
)
from src.data.india_stock_universe import INDIA_PPO_SYMBOLS
from src.data.india_synthetic_features import add_india_synthetic_features
from src.data.india_synthetic_market import (
    DEFAULT_OUTPUT_ROOT as DEFAULT_SYNTHETIC_DATA_ROOT,
    IndiaSyntheticMarketConfig,
    generate_india_synthetic_market_data,
)
from src.rl.environment.india_daily_portfolio_env import IndiaDailyPortfolioEnv
from src.rl.india_ppo_training import (
    IndiaPPOEnvironmentBundle,
    create_india_ppo_agent,
)
from src.rl.ppo_config import PPOConfig


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_ROOT = PROJECT_ROOT / ".artifacts" / "india_synthetic_ppo" / "runs"


@dataclass(frozen=True)
class IndiaSyntheticPreparation:
    dataset: IndiaDailyDataset
    scaler: IndiaFeatureScaler
    bundle: IndiaPPOEnvironmentBundle


def _read_synthetic_manifest(manifest_path: Path) -> dict[str, Any]:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"unable to read synthetic dataset manifest: {manifest_path}") from error
    if not isinstance(manifest, dict):
        raise ValueError("synthetic dataset manifest must be a JSON object")
    if (
        manifest.get("synthetic_data") is not True
        or manifest.get("synthetic") is not True
        or manifest.get("data_source") != "synthetic_generator"
        or manifest.get("source_type") != "india_synthetic"
    ):
        raise ValueError("India PPO synthetic workflow only accepts generated synthetic data")
    if tuple(manifest.get("symbol_universe", ())) != INDIA_PPO_SYMBOLS:
        raise ValueError("synthetic manifest does not match the configured six-stock universe")
    return manifest


def prepare_india_synthetic_training(
    *,
    data_csv: str | Path,
    data_manifest: str | Path,
    initial_capital: float = 100_000.0,
    transaction_cost_rate: float = 0.001,
    slippage_bps: float = 5.0,
) -> IndiaSyntheticPreparation:
    """Build isolated chronological environments from an explicitly synthetic dataset."""
    manifest_path = Path(data_manifest).expanduser().resolve()
    manifest = _read_synthetic_manifest(manifest_path)
    csv_path = Path(data_csv).expanduser().resolve()
    expected_hash = manifest.get("market_data_sha256")
    if not isinstance(expected_hash, str) or _sha256(csv_path) != expected_hash:
        raise ValueError("synthetic CSV hash does not match its provenance manifest")

    dataset = load_indian_daily_dataset(
        csv_path,
        manifest_json=manifest_path,
        symbols=INDIA_PPO_SYMBOLS,
    )
    dataset = add_india_synthetic_features(dataset)
    train_features = dataset.features.loc[
        (dataset.features.index >= dataset.splits.train[0])
        & (dataset.features.index <= dataset.splits.train[1])
    ]
    scaler = IndiaFeatureScaler.fit(train_features)
    train_env = IndiaDailyPortfolioEnv(
        dataset,
        partition="train",
        initial_capital=initial_capital,
        transaction_cost_rate=transaction_cost_rate,
        slippage_bps=slippage_bps,
    )
    validation_env = IndiaDailyPortfolioEnv(
        dataset,
        partition="validation",
        scaler=scaler,
        initial_capital=initial_capital,
        transaction_cost_rate=transaction_cost_rate,
        slippage_bps=slippage_bps,
    )
    test_env = IndiaDailyPortfolioEnv(
        dataset,
        partition="test",
        scaler=scaler,
        initial_capital=initial_capital,
        transaction_cost_rate=transaction_cost_rate,
        slippage_bps=slippage_bps,
    )
    for environment in (train_env, validation_env, test_env):
        observation, _ = environment.reset(seed=int(manifest["random_seed"]))
        if (
            observation.shape != environment.observation_space.shape
            or not np.isfinite(observation).all()
            or not environment.observation_space.contains(observation)
        ):
            raise RuntimeError("synthetic India PPO environment produced an invalid observation")
    return IndiaSyntheticPreparation(
        dataset=dataset,
        scaler=scaler,
        bundle=IndiaPPOEnvironmentBundle(
            dataset=dataset,
            scaler=scaler,
            train_env=train_env,
            validation_env=validation_env,
            test_env=test_env,
        ),
    )


def train_india_synthetic_ppo(
    *,
    data_csv: str | Path,
    data_manifest: str | Path,
    seed: int = 42,
    total_timesteps: int = 4096,
    output_root: str | Path | None = None,
    config: PPOConfig | None = None,
) -> dict[str, Any]:
    """Train and save one new PPO model using synthetic India prices only."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if (
        isinstance(total_timesteps, bool)
        or not isinstance(total_timesteps, int)
        or total_timesteps <= 0
    ):
        raise ValueError("total_timesteps must be a positive integer")
    selected_config = config or PPOConfig(seed=seed, device="cpu")
    selected_config.validate()
    preparation = prepare_india_synthetic_training(
        data_csv=data_csv,
        data_manifest=data_manifest,
    )
    model = create_india_ppo_agent(
        preparation.bundle,
        config=selected_config,
        verbose=0,
    )
    model.learn(
        total_timesteps=total_timesteps,
        tb_log_name="india_synthetic_ppo",
        log_interval=1,
    )

    root = Path(output_root) if output_root is not None else DEFAULT_ARTIFACT_ROOT
    root = root.expanduser().resolve()
    timestamp = datetime.now(timezone.utc)
    run_id = (
        f"india_synthetic_ppo_seed{seed}_"
        f"{timestamp.strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
    )
    output_dir = root / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    model_path = output_dir / "model.zip"
    model.save(str(model_path))
    data_manifest = json.loads(
        Path(data_manifest).expanduser().resolve().read_text(encoding="utf-8")
    )
    splits = preparation.dataset.splits
    training_manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "model_type": "Stable-Baselines3 PPO MlpPolicy",
        "training_timestamp": timestamp.isoformat(),
        "synthetic_data": True,
        "data_source": "synthetic_generator",
        "synthetic_dataset_id": data_manifest["dataset_id"],
        "synthetic_dataset_manifest": str(
            Path(data_manifest["market_data_file"]).with_name("manifest.json")
        ),
        "synthetic_dataset_csv": str(
            Path(data_manifest["market_data_file"]).resolve()
        ),
        "random_seed": seed,
        "total_timesteps": total_timesteps,
        "symbol_universe": list(INDIA_PPO_SYMBOLS),
        "training_period": [
            splits.train[0].isoformat(),
            splits.train[1].isoformat(),
        ],
        "validation_period": [
            splits.validation[0].isoformat(),
            splits.validation[1].isoformat(),
        ],
        "test_period": [
            splits.test[0].isoformat(),
            splits.test[1].isoformat(),
        ],
        "model_configuration": asdict(selected_config),
        "feature_names": list(preparation.scaler.feature_names),
        "feature_scaler": {
            "means": list(preparation.scaler.means),
            "scales": list(preparation.scaler.scales),
        },
        "environment_configuration": {
            "initial_capital": 100_000.0,
            "transaction_cost_rate": 0.001,
            "slippage_bps": 5.0,
            "max_asset_weight": 0.35,
            "min_cash_weight": 0.02,
        },
        "model_path": str(model_path),
        "model_sha256": _sha256(model_path),
        "training_started": True,
        "real_market_performance_claim": False,
    }
    manifest_path = output_dir / "model.manifest.json"
    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(training_manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return {
        "run_id": run_id,
        "model_path": str(model_path),
        "manifest_path": str(manifest_path),
        "output_directory": str(output_dir),
        "training_manifest": training_manifest,
    }


def prepare_and_train_india_synthetic_ppo(
    *,
    seed: int = 42,
    total_timesteps: int = 4096,
    sessions: int = 5 * 252,
    end_date: str | None = None,
    data_output_root: str | Path | None = None,
    artifact_output_root: str | Path | None = None,
) -> dict[str, Any]:
    """Generate an isolated synthetic dataset and train a model on it."""
    data_run = generate_india_synthetic_market_data(
        IndiaSyntheticMarketConfig(
            seed=seed,
            sessions=sessions,
            end_date=end_date,
        ),
        output_root=data_output_root,
    )
    trained = train_india_synthetic_ppo(
        data_csv=data_run["data_path"],
        data_manifest=data_run["manifest_path"],
        seed=seed,
        total_timesteps=total_timesteps,
        output_root=artifact_output_root,
    )
    return {"synthetic_data_run": data_run, **trained}


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic India OHLCV data and train a PPO model"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timesteps", type=int, default=4096)
    parser.add_argument("--sessions", type=int, default=5 * 252)
    parser.add_argument("--end-date")
    args = parser.parse_args(argv)
    result = prepare_and_train_india_synthetic_ppo(
        seed=args.seed,
        total_timesteps=args.timesteps,
        sessions=args.sessions,
        end_date=args.end_date,
    )
    print(json.dumps({
        "synthetic_data": True,
        "dataset_id": result["synthetic_data_run"]["dataset_id"],
        "data_path": result["synthetic_data_run"]["data_path"],
        "model_path": result["model_path"],
        "manifest_path": result["manifest_path"],
        "run_id": result["run_id"],
    }, indent=2))


if __name__ == "__main__":
    main()
