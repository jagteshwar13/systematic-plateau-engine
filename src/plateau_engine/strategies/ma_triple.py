"""Exercise I: Triple moving average long/short strategy (causal, no lookahead)."""

from __future__ import annotations

import pandas as pd

from plateau_engine.indicators import sma
from plateau_engine.strategies import StrategyResult


def generate_ma_triple_signals(
    df: pd.DataFrame,
    fast_window: int = 20,
    mid_window: int = 40,
    slow_window: int = 80,
) -> StrategyResult:
    """Go long when Close crosses above all 3 SMAs; exit if Close crosses below any.

    Go short when Close crosses below all 3 SMAs; exit if Close crosses above any.
    """
    if not (fast_window < mid_window < slow_window):
        raise ValueError("Expected fast_window < mid_window < slow_window.")

    close = df["Close"].astype(float)
    ma_fast = sma(close, fast_window)
    ma_mid = sma(close, mid_window)
    ma_slow = sma(close, slow_window)

    ma_max = pd.concat([ma_fast, ma_mid, ma_slow], axis=1).max(axis=1)
    ma_min = pd.concat([ma_fast, ma_mid, ma_slow], axis=1).min(axis=1)

    prev_close = close.shift(1)
    prev_max = ma_max.shift(1)
    prev_min = ma_min.shift(1)

    # Crossover definitions: unambiguous transition across the full MA envelope.
    cross_above_all = (prev_close <= prev_max) & (close > ma_max)
    cross_below_all = (prev_close >= prev_min) & (close < ma_min)
    break_below_any = close < ma_min
    break_above_any = close > ma_max

    signals_generated = int((cross_above_all | cross_below_all).fillna(False).sum())

    # Stateful position machine: 0 = flat, +1 = long, -1 = short.
    pos = pd.Series(0.0, index=df.index, dtype=float)
    state = 0
    for i in range(len(df)):
        if state == 0:
            if bool(cross_above_all.iloc[i]):
                state = 1
            elif bool(cross_below_all.iloc[i]):
                state = -1
        elif state == 1:
            if bool(break_below_any.iloc[i]):
                state = 0
        elif state == -1:
            if bool(break_above_any.iloc[i]):
                state = 0
        pos.iloc[i] = float(state)

    return StrategyResult(
        position=pos,
        signals_generated=signals_generated,
        params={
            "strategy": "ma_triple",
            "fast_window": fast_window,
            "mid_window": mid_window,
            "slow_window": slow_window,
        },
    )
