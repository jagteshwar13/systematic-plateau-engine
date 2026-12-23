"""Execute multi-index walk-forward plateau audits across all 5 strategies."""

from __future__ import annotations

from pathlib import Path
import yaml
import pandas as pd

from plateau_engine.data import fetch_ohlcv
from plateau_engine.strategies.donchian_hl import generate_donchian_signals
from plateau_engine.strategies.down_streak import generate_down_streak_signals
from plateau_engine.strategies.ma_triple import generate_ma_triple_signals
from plateau_engine.strategies.rsi_reversion import generate_rsi_reversion_signals
from plateau_engine.strategies.turtle_atr import generate_turtle_atr_signals
from plateau_engine.walkforward import run_walkforward_plateau


def build_specs() -> list[dict]:
    return [
        {
            "name": "down_streak",
            "fn": generate_down_streak_signals,
            "cols": ["down_days"],
            "default": {"down_days": 3, "exit_mode": "next_open"},
            "grid": [{"down_days": k, "exit_mode": "next_open"} for k in range(1, 7)],
        },
        {
            "name": "donchian_hl",
            "fn": generate_donchian_signals,
            "cols": ["entry_window", "exit_window"],
            "default": {"entry_window": 20, "exit_window": 20},
            "grid": [
                {"entry_window": n, "exit_window": m}
                for n in (15, 20, 30, 40)
                for m in (10, 15, 20, 30)
            ],
        },
        {
            "name": "ma_triple",
            "fn": generate_ma_triple_signals,
            "cols": ["fast_window", "mid_window", "slow_window"],
            "default": {"fast_window": 20, "mid_window": 40, "slow_window": 80},
            "grid": [
                {"fast_window": f, "mid_window": m, "slow_window": s}
                for f in (10, 20, 30)
                for m in (40, 50, 60)
                for s in (80, 100, 120)
            ],
        },
        {
            "name": "rsi_reversion",
            "fn": generate_rsi_reversion_signals,
            "cols": ["entry_threshold", "take_profit", "stop_loss"],
            "default": {"rsi_period": 14, "entry_threshold": 15.0, "exit_rsi": 75.0, "take_profit": 0.05, "stop_loss": -0.02},
            "grid": [
                {"rsi_period": 14, "entry_threshold": e, "exit_rsi": 75.0, "take_profit": tp, "stop_loss": sl}
                for e in (15.0, 20.0, 25.0, 30.0)
                for tp in (0.03, 0.05, 0.08)
                for sl in (-0.02, -0.04, -0.06)
            ],
        },
        {
            "name": "turtle_atr",
            "fn": generate_turtle_atr_signals,
            "cols": ["entry_window", "exit_window", "atr_stop_mult"],
            "default": {"entry_window": 20, "exit_window": 10, "atr_period": 14, "atr_stop_mult": 2.0},
            "grid": [
                {"entry_window": n, "exit_window": m, "atr_period": 14, "atr_stop_mult": mult}
                for n in (15, 20, 30)
                for m in (10, 15, 20)
                for mult in (1.5, 2.0, 3.0)
            ],
        },
    ]


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((repo / "configs/experiments.yaml").read_text(encoding="utf-8"))
    out_dir = repo / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "audit_summary.csv"

    base_bps = float(cfg["friction"]["base_bps_per_side"])
    mults = [float(m) for m in cfg["friction"]["multipliers"]]
    wf_cfg = cfg["walkforward"]

    existing = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    if not existing.empty:
        existing = existing.drop_duplicates(subset=["ticker", "strategy", "cost_bps"], keep="last")
        rows = existing.to_dict("records")
        done_keys = {
            (str(r["ticker"]), str(r["strategy"]), float(r["cost_bps"]))
            for r in rows
        }
    else:
        rows = []
        done_keys = set()
    for ticker in cfg["universe"]:
        df = fetch_ohlcv(
            ticker=ticker,
            start=cfg["start_date"],
            end=cfg["end_date"],
            cache_dir=repo / "data/cache",
        )
        for spec in build_specs():
            for mult in mults:
                cost_bps = base_bps * mult
                if (str(ticker), str(spec["name"]), float(cost_bps)) in done_keys:
                    continue
                out = run_walkforward_plateau(
                    df=df,
                    strategy_fn=spec["fn"],
                    param_grid=spec["grid"],
                    param_cols=spec["cols"],
                    default_params=spec["default"],
                    strategy_name=spec["name"],
                    ticker=ticker,
                    train_window_days=int(wf_cfg["train_window_days"]),
                    step_days=int(wf_cfg["step_days"]),
                    min_trades_floor=int(wf_cfg["min_trades_floor"]),
                    switch_margin=float(wf_cfg["switch_margin"]),
                    cost_bps_per_side=cost_bps,
                    trading_days=int(cfg["trading_days"]),
                )
                d = out.dynamic_tearsheet
                s = out.static_tearsheet
                mean_rho = float(out.rank_decay_log["spearman_rho"].mean())
                rows.append(
                    {
                        "ticker": ticker,
                        "strategy": spec["name"],
                        "cost_bps": cost_bps,
                        "dyn_sharpe": round(d.sharpe_ratio, 3),
                        "static_sharpe": round(s.sharpe_ratio, 3),
                        "bh_return": round(d.buy_and_hold_return, 3),
                        "dyn_return": round(d.strategy_return, 3),
                        "dyn_max_dd": round(d.max_drawdown, 3),
                        "dyn_dsr": round(d.dsr, 3),
                        "mean_rank_rho": round(mean_rho, 3) if pd.notna(mean_rho) else None,
                        "switches": out.param_switches,
                        "switch_turn_yr": round(out.switch_turnover_annual, 2),
                    }
                )

    summary = pd.DataFrame(rows)
    csv_path = out_dir / "audit_summary.csv"
    summary.to_csv(csv_path, index=False)
    print(f"Saved {csv_path} ({len(summary)} rows)")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
