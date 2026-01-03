# utils/features.py

import pandas as pd
import numpy as np

def add_technical_features(df: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """
    Add common technical indicators to a DataFrame with OHLCV data.
    
    Parameters:
    - df: DataFrame with columns ['open', 'high', 'low', 'close', 'volume'] and datetime index or 'date' column
    - prefix: Optional prefix for column names (e.g., for multiple timeframes)
    
    Returns:
    - df with new feature columns
    """
    df = df.copy()
    
    # Ensure sorted by date
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
    else:
        df = df.sort_index()
    
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Returns
    df[f"{prefix}ret_1"] = close.pct_change(1)
    df[f"{prefix}ret_5"] = close.pct_change(5)
    df[f"{prefix}ret_10"] = close.pct_change(10)

    # EMAs
    df[f"{prefix}ema_12"] = close.ewm(span=12, adjust=False).mean()
    df[f"{prefix}ema_20"] = close.ewm(span=20, adjust=False).mean()
    df[f"{prefix}ema_26"] = close.ewm(span=26, adjust=False).mean()
    df[f"{prefix}ema_50"] = close.ewm(span=50, adjust=False).mean()
    df[f"{prefix}ema_100"] = close.ewm(span=100, adjust=False).mean()
    df[f"{prefix}ema_200"] = close.ewm(span=200, adjust=False).mean()

    # SMA
    df[f"{prefix}sma_50"] = close.rolling(50).mean()
    df[f"{prefix}sma_200"] = close.rolling(200).mean()

    # RSI
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss
    df[f"{prefix}rsi"] = 100 - (100 / (1 + rs))

    # ADX
    plus_dm = high.diff().clip(lower=0)
    minus_dm = low.diff().clip(upper=0).abs()
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=1/14).mean() / atr)
    minus_di = 100 * (minus_dm.ewm(alpha=1/14).mean() / atr)
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di)) * 100
    df[f"{prefix}adx"] = dx.rolling(14).mean()

    # MACD
    df[f"{prefix}macd"] = df[f"{prefix}ema_12"] - df[f"{prefix}ema_26"]
    df[f"{prefix}macd_signal"] = df[f"{prefix}macd"].ewm(span=9, adjust=False).mean()
    df[f"{prefix}macd_hist"] = df[f"{prefix}macd"] - df[f"{prefix}macd_signal"]

    # Bollinger Bands
    df[f"{prefix}bb_mid"] = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    df[f"{prefix}bb_upper"] = df[f"{prefix}bb_mid"] + 2 * bb_std
    df[f"{prefix}bb_lower"] = df[f"{prefix}bb_mid"] - 2 * bb_std
    df[f"{prefix}bb_width"] = df[f"{prefix}bb_upper"] - df[f"{prefix}bb_lower"]
    df[f"{prefix}bb_position"] = (close - df[f"{prefix}bb_lower"]) / df[f"{prefix}bb_width"]

    # Volume features
    df[f"{prefix}vol_sma_20"] = volume.rolling(20).mean()
    df[f"{prefix}vol_ratio"] = volume / df[f"{prefix}vol_sma_20"]
    df[f"{prefix}vol_breakout"] = (df[f"{prefix}vol_ratio"] > 2).astype(int)

    # VWAP (session reset not included — for intraday use separate function)
    typical_price = (high + low + close) / 3
    df[f"{prefix}vwap"] = (typical_price * volume).cumsum() / volume.cumsum()

    # Price position
    df[f"{prefix}price_vs_vwap"] = close / df[f"{prefix}vwap"] - 1

    return df

def add_orb_features(df: pd.DataFrame, orb_minutes: int = 15) -> pd.DataFrame:
    """
    Add Opening Range Breakout features for intraday data.
    Assumes df has 'ist' column in IST timezone.
    """
    df = df.copy()
    df["hour"] = df["ist"].dt.hour
    df["minute"] = df["ist"].dt.minute

    # Opening Range: first orb_minutes minutes (default 15 = 9:15–9:30)
    orb_mask = (df["hour"] == 9) & (df["minute"] < (15 + orb_minutes))
    orb_data = df[orb_mask]

    if not orb_data.empty:
        orb_high = orb_data["high"].max()
        orb_low = orb_data["low"].min()
    else:
        orb_high = orb_low = np.nan

    df["orb_high"] = orb_high
    df["orb_low"] = orb_low
    df["orb_mid"] = (orb_high + orb_low) / 2 if not np.isnan(orb_high) else np.nan

    df["above_orb"] = (df["close"] > orb_high).astype(int)
    df["below_orb"] = (df["close"] < orb_low).astype(int)

    return df

def add_targets(df: pd.DataFrame, horizon: int = 20, threshold: float = 0.003) -> pd.DataFrame:
    """
    Add future return targets for ML training.
    horizon: minutes ahead (for intraday) or days (for daily)
    threshold: minimum return to consider "positive"
    """
    df = df.copy()
    future_close = df["close"].shift(-horizon)
    df["future_return"] = (future_close - df["close"]) / df["close"]
    df["target_up"] = (df["future_return"] > threshold).astype(int)
    df["target_down"] = (df["future_return"] < -threshold).astype(int)
    df["target"] = df["target_up"] - df["target_down"]  # +1 up, -1 down, 0 flat
    return df