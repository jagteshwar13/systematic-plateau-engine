"""Exercise II: Consecutive down-day reversal strategy (causal, no lookahead)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from plateau_engine.strategies import StrategyResult


def generate_down_streak_signals(
    df: pd.DataFrame,
    down_days: int = 3,
    exit_mode: str = "next_open",
) -> StrategyResult:
    """Go long after `down_days` consecutive close-to-close declines.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV DataFrame with 'Open' and 'Close'.
    down_days : int
        Number of consecutive negative close-to-close days required to trigger.
    exit_mode : {'next_open', 'same_close'}
        - 'next_open': hold 1 full lagged bar (matching next-day open/exit cadence).
        - 'same_close': flat immediately on the following signal bar.
    """
    if down_days < 1:
        raise ValueError("down_days must be >= 1")
    if exit_mode not in {"next_open", "same_close"}:
        raise ValueError("exit_mode must be 'next_open' or 'same_close'")

    close = df["Close"].astype(float)
    # Strictly causal daily close-to-close decline indicator.
    is_down = (close.diff() < 0.0).astype(int)

    # Count consecutive down days ending at bar t.
    streak = np.zeros(len(close), dtype=int)
    vals = is_down.to_numpy()
    for i in range(len(vals)):
        if vals[i] == 1:
            streak[i] = streak[i - 1] + 1 if i > 0 else 1
        else:
            streak[i] = 0

    entry_trigger = pd.Series(streak >= down_days, index=df.index)
    signals_generated = int(entry_trigger.sum())

    # Build raw target position series; metrics.py applies t -> t+1 execution lag.
    pos = pd.Series(0.0, index=df.index, dtype=float)
    arr = pos.to_numpy()
    trig = entry_trigger.to_numpy()

    i = 0
    while i < len(arr):
        if trig[i]:
            arr[i] = 1.0
            if exit_mode == "next_open" and i + 1 < len(arr):
                # Hold one extra bar before flattening to approximate next-day exit.
                arr[i + 1] = 1.0
                i += 2
                continue
        i += 1

    return StrategyResult(
        position=pos,
        signals_generated=signals_generated,
        params={"strategy": "down_streak", "down_days": down_days, "exit_mode": exit_mode},
    )
