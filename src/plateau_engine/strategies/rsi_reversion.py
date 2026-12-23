"""Exercise III: RSI mean-reversion strategy with TP/SL state machine."""

from __future__ import annotations

import pandas as pd

from plateau_engine.indicators import rsi_wilder
from plateau_engine.strategies import StrategyResult


def generate_rsi_reversion_signals(
    df: pd.DataFrame,
    rsi_period: int = 14,
    entry_threshold: float = 15.0,
    exit_rsi: float = 75.0,
    take_profit: float = 0.05,
    stop_loss: float = -0.02,
) -> StrategyResult:
    """Enter long when RSI < entry_threshold; exit on TP, SL, or RSI > exit_rsi.

    Evaluates exit thresholds on close-to-close return from entry bar to avoid
    intrabar stop/target ambiguity in daily bars.
    """
    close = df["Close"].astype(float)
    rsi = rsi_wilder(close, period=rsi_period)

    entry_cond = rsi < entry_threshold
    signals_generated = int(entry_cond.fillna(False).sum())

    pos = pd.Series(0.0, index=df.index, dtype=float)
    in_pos = False
    entry_price = 0.0

    for i in range(len(df)):
        c = float(close.iloc[i])
        r = float(rsi.iloc[i]) if pd.notna(rsi.iloc[i]) else 50.0

        if not in_pos:
            if bool(entry_cond.iloc[i]):
                in_pos = True
                entry_price = c
                pos.iloc[i] = 1.0
        else:
            ret_from_entry = (c / entry_price) - 1.0 if entry_price > 0 else 0.0
            if (ret_from_entry >= take_profit) or (ret_from_entry <= stop_loss) or (r > exit_rsi):
                in_pos = False
                entry_price = 0.0
                pos.iloc[i] = 0.0
            else:
                pos.iloc[i] = 1.0

    return StrategyResult(
        position=pos,
        signals_generated=signals_generated,
        params={
            "strategy": "rsi_reversion",
            "rsi_period": rsi_period,
            "entry_threshold": entry_threshold,
            "exit_rsi": exit_rsi,
            "take_profit": take_profit,
            "stop_loss": stop_loss,
        },
    )
