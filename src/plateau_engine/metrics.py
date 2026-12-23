"""Standardized tear-sheet, trade ledger, and multiple-testing diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass
class TearSheet:
    buy_and_hold_return: float
    strategy_return: float
    excess_return: float
    annualized_return: float
    annualized_vol: float
    sharpe_ratio: float
    psr: float
    dsr: float
    max_drawdown: float
    positive_trades: int
    negative_trades: int
    signals_generated: int
    signals_traded: int
    avg_pnl_per_trade: float
    hit_ratio: float
    max_win: float
    max_loss: float
    turnover_annual: float


def extract_trade_pnls(position: pd.Series, asset_returns: pd.Series) -> np.ndarray:
    """Group contiguous non-zero position episodes into per-trade compounded returns."""
    pos = position.fillna(0.0).to_numpy(dtype=float)
    rets = asset_returns.fillna(0.0).to_numpy(dtype=float)

    trades: list[float] = []
    in_trade = False
    acc_log = 0.0

    for p, r in zip(pos, rets):
        if p != 0.0:
            acc_log += np.log1p(np.clip(p * r, -0.9999, None))
            in_trade = True
        elif in_trade:
            trades.append(float(np.expm1(acc_log)))
            acc_log = 0.0
            in_trade = False

    if in_trade:
        trades.append(float(np.expm1(acc_log)))

    return np.array(trades, dtype=float)


def probabilistic_sharpe_ratio(returns: pd.Series, benchmark_sr: float = 0.0) -> float:
    """Bailey & Lopez de Prado (2012) PSR adjusted for skew and kurtosis."""
    r = returns.dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 10 or np.std(r, ddof=1) == 0.0:
        return 0.0
    sr = np.mean(r) / np.std(r, ddof=1)
    skew = float(pd.Series(r).skew())
    kurt = float(pd.Series(r).kurtosis()) + 3.0  # Pearson kurtosis
    denom_sq = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2)
    if denom_sq <= 0.0:
        return 0.0
    z = (sr - benchmark_sr) * np.sqrt(max(n - 1, 1)) / np.sqrt(denom_sq)
    return float(norm.cdf(z))


def deflated_sharpe_ratio(returns: pd.Series, num_trials: int = 1) -> float:
    """Expected-maximum-Sharpe haircut (Bailey & Lopez de Prado 2014) for grid multiplicity."""
    r = returns.dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 10 or np.std(r, ddof=1) == 0.0 or num_trials <= 1:
        return probabilistic_sharpe_ratio(returns, benchmark_sr=0.0)

    euler_mascheroni = 0.5772156649015329
    z1 = norm.ppf(1.0 - 1.0 / num_trials)
    z2 = norm.ppf(1.0 - 1.0 / (num_trials * np.e))
    sr_star = ((1.0 - euler_mascheroni) * z1 + euler_mascheroni * z2) / np.sqrt(n)
    return probabilistic_sharpe_ratio(returns, benchmark_sr=float(sr_star))


def compute_tearsheet(
    close: pd.Series,
    position: pd.Series,
    signals_generated: int,
    cost_bps_per_side: float = 0.0,
    trading_days: int = 252,
    num_trials: int = 1,
) -> tuple[TearSheet, pd.DataFrame]:
    """Compute QuantInsti + MFE tear sheet using strict t -> t+1 execution lag."""
    asset_ret = close.pct_change().fillna(0.0)
    pos_lagged = position.shift(1).fillna(0.0)
    turnover = pos_lagged.diff().abs().fillna(pos_lagged.abs())
    cost_ret = turnover * (cost_bps_per_side / 10_000.0)

    strat_ret = pos_lagged * asset_ret - cost_ret
    bh_ret = asset_ret

    equity_strat = (1.0 + strat_ret).cumprod()
    equity_bh = (1.0 + bh_ret).cumprod()
    drawdown = equity_strat / equity_strat.cummax() - 1.0

    n_days = max(len(strat_ret), 1)
    ann_ret = float(equity_strat.iloc[-1] ** (trading_days / n_days) - 1.0)
    vol_daily = float(strat_ret.std(ddof=1))
    ann_vol = float(vol_daily * np.sqrt(trading_days))
    sharpe = float((strat_ret.mean() / vol_daily) * np.sqrt(trading_days)) if vol_daily > 0 else 0.0

    trade_pnls = extract_trade_pnls(pos_lagged, asset_ret)
    pos_trades = int(np.sum(trade_pnls > 0))
    neg_trades = int(np.sum(trade_pnls < 0))
    n_trades = len(trade_pnls)

    sheet = TearSheet(
        buy_and_hold_return=float(equity_bh.iloc[-1] - 1.0),
        strategy_return=float(equity_strat.iloc[-1] - 1.0),
        excess_return=float((equity_strat.iloc[-1] - 1.0) - (equity_bh.iloc[-1] - 1.0)),
        annualized_return=ann_ret,
        annualized_vol=ann_vol,
        sharpe_ratio=sharpe,
        psr=probabilistic_sharpe_ratio(strat_ret),
        dsr=deflated_sharpe_ratio(strat_ret, num_trials=num_trials),
        max_drawdown=float(drawdown.min()),
        positive_trades=pos_trades,
        negative_trades=neg_trades,
        signals_generated=int(signals_generated),
        signals_traded=int(n_trades),
        avg_pnl_per_trade=float(np.mean(trade_pnls)) if n_trades else 0.0,
        hit_ratio=float(pos_trades / n_trades) if n_trades else 0.0,
        max_win=float(np.max(trade_pnls)) if n_trades else 0.0,
        max_loss=float(np.min(trade_pnls)) if n_trades else 0.0,
        turnover_annual=float(turnover.mean() * trading_days),
    )

    ledger = pd.DataFrame(
        {
            "position_raw": position,
            "position_exec": pos_lagged,
            "asset_ret": asset_ret,
            "turnover": turnover,
            "cost_ret": cost_ret,
            "strat_ret": strat_ret,
            "equity_strat": equity_strat,
            "equity_bh": equity_bh,
            "drawdown": drawdown,
        },
        index=close.index,
    )
    return sheet, ledger
