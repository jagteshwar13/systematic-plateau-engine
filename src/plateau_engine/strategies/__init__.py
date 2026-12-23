"""QuantInsti strategy modules with unified position/signal output contracts."""

from dataclasses import dataclass
import pandas as pd


@dataclass
class StrategyResult:
    """Standardized output returned by every strategy generator."""

    position: pd.Series
    signals_generated: int
    params: dict
