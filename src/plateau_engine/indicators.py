"""Causal technical indicators (no lookahead) for QuantInsti exercise grids."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple moving average."""
    return series.rolling(window=window, min_periods=window).mean()


def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder-smoothed RSI (matches TA-Lib RSI convention on close-to-close deltas)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where((avg_gain != 0.0) | (avg_loss != 0.0), 50.0)
    rsi.iloc[:period] = np.nan
    return rsi


def atr_wilder(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder Average True Range using OHLC bars."""
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def donchian_channels(df: pd.DataFrame, entry_window: int = 20, exit_window: int = 20) -> pd.DataFrame:
    """Strictly lagged Donchian high/low channels so bar t never sees bar t's own extreme."""
    prior_high = df["High"].shift(1).rolling(window=entry_window, min_periods=entry_window).max()
    prior_low = df["Low"].shift(1).rolling(window=exit_window, min_periods=exit_window).min()
    return pd.DataFrame({"donchian_high": prior_high, "donchian_low": prior_low}, index=df.index)


def realized_volatility(close: pd.Series, window: int = 21, trading_days: int = 252) -> pd.Series:
    """Annualized trailing log-return volatility (causal)."""
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(window=window, min_periods=window).std() * np.sqrt(trading_days)
