"""Pure technical indicator functions.

Each function accepts a DataFrame and returns a *new* DataFrame with the
indicator column appended. The original is never mutated.

All maths is plain numpy/pandas — no external TA library dependency.
"""

import numpy as np
import pandas as pd


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Append RSI column using Wilder's smoothed moving average."""
    df = df.copy()
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # alpha = 1/period gives Wilder's smoothing
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    # When avg_loss is 0 the RS is infinite and RSI should be 100.
    rsi = np.where(
        avg_loss == 0,
        100.0,
        100 - (100 / (1 + avg_gain / avg_loss.replace(0, np.nan))),
    )
    df["rsi"] = pd.array(rsi, dtype="float64")
    return df


def add_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """Append macd_line, macd_signal, and macd_hist columns."""
    df = df.copy()
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    df["macd_line"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd_line"].ewm(span=signal, adjust=False).mean()
    df["macd_hist"] = df["macd_line"] - df["macd_signal"]
    return df


def add_ema(df: pd.DataFrame, period: int, column: str = "close") -> pd.DataFrame:
    """Append EMA column named ``ema_{period}``."""
    df = df.copy()
    df[f"ema_{period}"] = df[column].ewm(span=period, adjust=False).mean()
    return df


def add_sma(df: pd.DataFrame, period: int, column: str = "close") -> pd.DataFrame:
    """Append SMA column named ``sma_{period}``."""
    df = df.copy()
    df[f"sma_{period}"] = df[column].rolling(window=period).mean()
    return df


def compute_all(df: pd.DataFrame, config) -> pd.DataFrame:
    """Apply every indicator and return the enriched DataFrame."""
    df = add_rsi(df, period=config.rsi_period)
    df = add_macd(df)
    df = add_ema(df, period=config.ema_fast)
    df = add_ema(df, period=config.ema_slow)
    df = add_sma(df, period=50)
    df = add_sma(df, period=200)
    return df
