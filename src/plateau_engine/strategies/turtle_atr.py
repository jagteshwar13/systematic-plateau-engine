"""Exercise IV: Event-driven Turtle / ATR breakout strategy (no lookahead)."""

from __future__ import annotations

import pandas as pd

from plateau_engine.indicators import atr_wilder, donchian_channels
from plateau_engine.strategies import StrategyResult


def generate_turtle_atr_signals(
    df: pd.DataFrame,
    entry_window: int = 20,
    exit_window: int = 10,
    atr_period: int = 14,
    atr_stop_mult: float = 2.0,
) -> StrategyResult:
    """Stateful Turtle-style breakout with lagged Donchian channels and ATR stop.

    Enters long when Close > prior N-day High; exits on Close < prior M-day Low
    or if price falls `atr_stop_mult * ATR` below entry/highest-close ratchet.
    """
    ch = donchian_channels(df, entry_window=entry_window, exit_window=exit_window)
    atr = atr_wilder(df, period=atr_period)
    close = df["Close"].astype(float)

    entry_cond = close > ch["donchian_high"]
    exit_channel = close < ch["donchian_low"]
    signals_generated = int(entry_cond.fillna(False).sum())

    pos = pd.Series(0.0, index=df.index, dtype=float)
    in_pos = False
    peak_close = 0.0
    entry_atr = 0.0

    for i in range(len(df)):
        c = float(close.iloc[i])
        a = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else 0.0

        if not in_pos:
            if bool(entry_cond.iloc[i]) and a > 0.0:
                in_pos = True
                peak_close = c
                entry_atr = a
                pos.iloc[i] = 1.0
        else:
            peak_close = max(peak_close, c)
            stop_price = peak_close - atr_stop_mult * entry_atr
            if bool(exit_channel.iloc[i]) or (c <= stop_price):
                in_pos = False
                peak_close = 0.0
                entry_atr = 0.0
                pos.iloc[i] = 0.0
            else:
                pos.iloc[i] = 1.0

    return StrategyResult(
        position=pos,
        signals_generated=signals_generated,
        params={
            "strategy": "turtle_atr",
            "entry_window": entry_window,
            "exit_window": exit_window,
            "atr_period": atr_period,
            "atr_stop_mult": atr_stop_mult,
        },
    )
