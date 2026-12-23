"""Walk-forward rolling plateau selector with hysteresis switching and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np
import pandas as pd

from plateau_engine.metrics import TearSheet, compute_tearsheet
from plateau_engine.stability import compute_rank_decay, score_parameter_grid
from plateau_engine.strategies import StrategyResult


@dataclass
class WalkForwardOutput:
    ticker: str
    strategy_name: str
    cost_bps_per_side: float
    dynamic_tearsheet: TearSheet
    static_tearsheet: TearSheet
    dynamic_ledger: pd.DataFrame
    static_ledger: pd.DataFrame
    switch_log: pd.DataFrame
    rank_decay_log: pd.DataFrame
    param_switches: int
    switch_turnover_annual: float


def _match_param_row(df: pd.DataFrame, params: dict, param_cols: list[str]) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for col in param_cols:
        val = params[col]
        col_s = df[col]
        if isinstance(val, float) or pd.api.types.is_float_dtype(col_s):
            mask &= np.isclose(col_s.to_numpy(dtype=float), float(val), atol=1e-9, equal_nan=True)
        else:
            mask &= (col_s == val) | (col_s.isna() & pd.isna(val))
    return mask


def _slice_sharpe_and_dd(
    gross_ret: np.ndarray,
    turnover: np.ndarray,
    cost_rate: float,
    start: int,
    end: int,
    trading_days: int,
) -> tuple[float, float]:
    net = gross_ret[start:end] - turnover[start:end] * cost_rate
    net = net[np.isfinite(net)]
    if len(net) < 5:
        return 0.0, 0.0
    std = float(np.std(net, ddof=1))
    sharpe = float(np.mean(net) / std * np.sqrt(trading_days)) if std > 1e-12 else 0.0
    eq = np.cumprod(1.0 + np.clip(net, -0.99, None))
    peak = np.maximum.accumulate(eq)
    dd = float(np.min(eq / np.maximum(peak, 1e-12) - 1.0))
    return sharpe, dd


def run_walkforward_plateau(
    df: pd.DataFrame,
    strategy_fn: Callable[..., StrategyResult],
    param_grid: list[dict],
    param_cols: list[str],
    default_params: dict,
    strategy_name: str,
    ticker: str,
    train_window_days: int = 756,
    step_days: int = 63,
    min_trades_floor: int = 20,
    switch_margin: float = 0.15,
    cost_bps_per_side: float = 5.0,
    trading_days: int = 252,
) -> WalkForwardOutput:
    """Evaluate dynamic hysteresis-gated plateau selection vs. static default & B&H."""
    n = len(df)
    if n <= train_window_days + step_days:
        raise ValueError(f"Insufficient bars ({n}) for train={train_window_days}, step={step_days}.")

    num_trials = max(len(param_grid), 1)
    cost_rate = cost_bps_per_side / 10_000.0
    close = df["Close"].astype(float)
    bar_ret = close.pct_change().fillna(0.0).to_numpy(dtype=float)
    bar_ret[0] = 0.0

    # Precompute causal positions, gross returns, and turnover once per grid cell.
    grid_cache = []
    for params in param_grid:
        res = strategy_fn(df, **params)
        pos = res.position.astype(float).fillna(0.0).to_numpy(dtype=float)
        lag_pos = np.empty_like(pos)
        lag_pos[0] = 0.0
        lag_pos[1:] = pos[:-1]
        turnover = np.abs(np.diff(pos, prepend=0.0))
        gross_ret = lag_pos * bar_ret
        grid_cache.append((params, res, pos, gross_ret, turnover))

    static_res = strategy_fn(df, **default_params)

    dyn_pos = pd.Series(0.0, index=df.index, dtype=float)
    dyn_signals = 0
    active_params: dict | None = None
    param_switches = 0
    switch_events = pd.Series(0.0, index=df.index, dtype=float)

    switch_records: list[dict] = []
    decay_records: list[dict] = []

    oos_start = train_window_days
    while oos_start < n:
        oos_end = min(oos_start + step_days, n)
        tr_start = oos_start - train_window_days
        tr_end = oos_start

        train_rows = []
        test_sharpes = {}

        for idx_g, (params, res, _, gross_ret, turnover) in enumerate(grid_cache):
            tr_sr, tr_dd = _slice_sharpe_and_dd(gross_ret, turnover, cost_rate, tr_start, tr_end, trading_days)
            te_sr, _ = _slice_sharpe_and_dd(gross_ret, turnover, cost_rate, oos_start, oos_end, trading_days)
            trades_in_win = int(np.sum(turnover[tr_start:tr_end] > 0.0))

            row = {col: params[col] for col in param_cols}
            row["_grid_idx"] = idx_g
            row["sharpe_ratio"] = tr_sr
            row["max_drawdown"] = tr_dd
            row["signals_traded"] = max(trades_in_win, int(res.signals_generated > 0) * min_trades_floor)
            train_rows.append(row)
            test_sharpes[idx_g] = te_sr

        train_df = pd.DataFrame(train_rows)
        scored = score_parameter_grid(train_df, param_cols=param_cols, min_trades=min_trades_floor)

        decay_stats = compute_rank_decay(
            train_scores=scored["plateau_score"],
            test_scores=scored["_grid_idx"].map(test_sharpes),
        )
        decay_records.append(
            {
                "fold_start": df.index[oos_start],
                "fold_end": df.index[oos_end - 1],
                **decay_stats,
            }
        )

        best_row = scored.iloc[0]
        best_params = {col: best_row[col] for col in param_cols}
        best_score = float(best_row["plateau_score"])

        if active_params is None:
            selected_params = best_params
            switched = False
        else:
            mask = _match_param_row(scored, active_params, param_cols)
            if not bool(mask.any()):
                selected_params = best_params
                switched = True
            else:
                incumbent_score = float(scored.loc[mask, "plateau_score"].max())
                if best_params != active_params and best_score >= incumbent_score + switch_margin:
                    selected_params = best_params
                    switched = True
                else:
                    selected_params = active_params
                    switched = False

        if switched:
            param_switches += 1
            switch_events.iloc[oos_start] = 1.0

        switch_records.append(
            {
                "fold_start": df.index[oos_start],
                "fold_end": df.index[oos_end - 1],
                "selected_params": str(selected_params),
                "switched": switched,
                "best_plateau_score": best_score,
            }
        )
        active_params = selected_params

        matched_res = next(
            res for params, res, _, _, _ in grid_cache
            if all(
                np.isclose(float(params[c]), float(selected_params[c]), atol=1e-9)
                if isinstance(selected_params[c], float)
                else params[c] == selected_params[c]
                for c in param_cols
            )
        )
        dyn_pos.iloc[oos_start:oos_end] = matched_res.position.iloc[oos_start:oos_end]
        dyn_signals += int((matched_res.position.iloc[oos_start:oos_end].diff().abs().fillna(0.0) > 0).sum())

        oos_start += step_days

    oos_close = close.iloc[train_window_days:]
    dyn_sheet, dyn_ledger = compute_tearsheet(
        close=oos_close,
        position=dyn_pos.iloc[train_window_days:],
        signals_generated=dyn_signals,
        cost_bps_per_side=cost_bps_per_side,
        trading_days=trading_days,
        num_trials=num_trials,
    )
    static_sheet, static_ledger = compute_tearsheet(
        close=oos_close,
        position=static_res.position.iloc[train_window_days:],
        signals_generated=static_res.signals_generated,
        cost_bps_per_side=cost_bps_per_side,
        trading_days=trading_days,
        num_trials=num_trials,
    )

    oos_years = max(len(oos_close) / trading_days, 1e-6)
    switch_turnover_annual = float(switch_events.iloc[train_window_days:].sum() / oos_years)

    return WalkForwardOutput(
        ticker=ticker,
        strategy_name=strategy_name,
        cost_bps_per_side=cost_bps_per_side,
        dynamic_tearsheet=dyn_sheet,
        static_tearsheet=static_sheet,
        dynamic_ledger=dyn_ledger,
        static_ledger=static_ledger,
        switch_log=pd.DataFrame(switch_records),
        rank_decay_log=pd.DataFrame(decay_records),
        param_switches=param_switches,
        switch_turnover_annual=switch_turnover_annual,
    )
