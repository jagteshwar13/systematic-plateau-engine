"""Real market data loader and calendar alignment for systematic-plateau-engine."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import yfinance as yf


def fetch_ohlcv(
    ticker: str,
    start: str = "2008-01-01",
    end: str | None = None,
    cache_dir: Path | str = Path("data/cache"),
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download real daily OHLCV bars from yfinance and cache locally as CSV.

    Normalizes columns to ['Open', 'High', 'Low', 'Close', 'Adj_Close', 'Volume']
    with a timezone-naive DatetimeIndex sorted ascending and deduplicated.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    safe_name = ticker.replace("^", "IDX_").replace("/", "_")
    csv_file = cache_path / f"{safe_name}_{start}_{end or 'latest'}.csv"

    if csv_file.exists() and not force_refresh:
        df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df.sort_index()

    raw = yf.download(
        tickers=ticker,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance returned empty data for {ticker} ({start} to {end}).")

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    rename_map = {
        "Open": "Open",
        "High": "High",
        "Low": "Low",
        "Close": "Close",
        "Adj Close": "Adj_Close",
        "Volume": "Volume",
    }
    df = raw.rename(columns=rename_map)
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required OHLCV columns for {ticker}: {missing}")

    if "Adj_Close" not in df.columns:
        df["Adj_Close"] = df["Close"]

    df = df[["Open", "High", "Low", "Close", "Adj_Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0.0)

    df.to_csv(csv_file)
    return df
