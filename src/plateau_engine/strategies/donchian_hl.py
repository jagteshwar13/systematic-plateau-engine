"""Exercise V: Asymmetric Donchian High/Low breakout strategy (no lookahead)."""

from __future__ import annotations

import pandas as pd

from plateau_engine.indicators import donchian_channels
from plateau_engine.strategies import StrategyResult


def generate_donchian_signals(
    df: pd.DataFrame,
    entry_window: int = 20,
    exit_window: int = 20,
) -> StrategyResult:
    """Go long when Close > prior N-day High; exit when Close < prior M-day Low.

    Uses strictly shifted Donchian channels from indicators.py so bar t never
    participates in its own breakout threshold.
    """
    if entry_window < 2 or exit_window < 2:
        raise ValueError("entry_window and exit_window must be >= 2")

    ch = donchian_channels(df, entry_window=entry_window, exit_window=exit_window)
    close = df["Close"].astype(float)

    long_entry = close > ch["donchian_high"]
    long_exit = close < ch["donchian_low"]

    signals_generated = int(long_entry.fillna(False).sum())

    # Stateful position machine so overlapping breakout bars do not reset state.
    pos = pd.Series(0.0, index=df.index, dtype=float)
    in_pos = False
    for i in range(len(df)):
        if not in_pos and bool(long_entry.iloc[i]):
            in_pos = True
        elif in_pos and bool(long_exit.iloc[i]):
            in_pos = False
        pos.iloc[i] = 1.0 if in_pos else 0.0

    return StrategyResult(
        position=pos,
        signals_generated=signals_generated,
        params={
            "strategy": "donchian_hl",
            "entry_window": entry_window,
            "exit_window": exit_window,
        },
    )
