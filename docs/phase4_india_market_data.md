# Phase 4: India Daily Market Data Integration

## Provider interface

`src/data/india_market_provider.py` provides a provider interface for India
ETF daily OHLCV data. The first implementation uses the repository-declared
`yfinance` dependency and Yahoo Chart History.

NSE symbols use the `.NS` suffix and BSE symbols use `.BO`. Symbols may be
configured with or without the suffix.

The provider:

- accepts a start/end date and configured India ETF symbols;
- requests completed daily history;
- excludes the current India date to avoid an incomplete current session;
- requires Open, High, Low, Close, Adj Close and Volume;
- rejects missing, duplicate, non-finite, negative-volume and inconsistent OHLCV;
- preserves gaps rather than filling or fabricating sessions;
- retries provider failures according to configuration;
- returns normalized Phase 1 `Date/Symbol/Open/High/Low/Close/Adjusted Close/Volume` rows.

## Download location

`download_india_etf_data()` writes to `data/india_daily/` by default:

```text
data/india_daily/
  raw/
    <SYMBOL>_daily.csv
    india_etf_provider_combined.csv
    india_etf_actions.csv
  validated/
    indian_etf_validated.csv
  india_market_data_manifest.json
  indian_etf_ingestion_manifest.json
```

Raw provider files are retained separately from validated CSV output.

## Provenance and licensing

The generated manifest records provider, source, exchange, symbols, UTC
retrieval timestamp, requested historical range, adjusted-price method,
license/permission status and corporate-action verification status.

Yahoo/yfinance public availability does not establish rights for ML training.
The default status is `unverified`. Set
`INDIA_DATA_LICENSE_STATUS=approved` only after written/provider permission is
obtained. Explicit approval is never inferred from successful download.

Without approval:

- data download and CSV validation may complete;
- `training_ready` remains false;
- PPO preparation rejects the dataset.

## Tests

Provider tests use mock `Ticker.history()` responses and do not access the live
Yahoo API or real market data.

## Provider-backed latest-data endpoint

```text
GET /api/india/market-data/provider-latest
```

The provider-backed endpoint is kept separate from the synthetic demo. It
requests an inclusive seven-calendar-day range in India local time. Calendar
dates are not treated as trading sessions: it reports provider-observed dates
and does not infer holidays or fill missing observations. The response and a
separate versioned snapshot are stored under
`data/india_daily/latest_7d_runs/`.

It is blocked by default and requires all three process settings:

- `INDIA_DATA_LICENSE_STATUS=approved`
- `INDIA_DATA_PERMISSION_EVIDENCE_REFERENCE=<reference to verified permission>`
- `INDIA_LATEST_DATA_FETCH_ENABLED=true`

Set these only after the relevant provider's retention and intended-use
permission has been independently verified. These settings are assertions, not
proof that permission was verified. The endpoint does not generate or return
Adjusted Close in the API's OHLCV records or validated CSV, and it does not fill
stale or missing prices. A provider must implement bounded daily `fetch`; the
current Alpha Vantage adapter does not, so it is rejected.

The demo endpoint `GET /api/india/market-data/latest` is separate and serves
only the locally generated synthetic India dataset. It never calls a provider;
see [India synthetic portfolio rebalancer](./india_synthetic_rebalancer.md).

From the repository root, start the existing API with:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.analytics_api:app --host 127.0.0.1 --port 8000
```

Without the explicit permission settings above, the provider-backed endpoint
returns HTTP 503 without creating a provider or making a data request.
