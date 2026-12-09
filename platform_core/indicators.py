"""Technical analysis indicators anchored in Derek Banas's Python4Finance toolkit.

Includes Bollinger Bands (with squeeze bandwidth percentile), Ichimoku Cloud
(strictly lookahead-free for signal logic), moving averages, relative volume
(RVOL), ATR, daily/cumulative returns, and rolling Sharpe ratio.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def add_returns(df: pd.DataFrame, price_col: str = "close", sharpe_window: int = 60) -> pd.DataFrame:
    """Add daily return, cumulative return, and annualized rolling Sharpe ratio."""
    out = df.copy()
    price = out[price_col].astype(float)
    ret = price.pct_change()
    out["daily_return"] = ret
    out["cum_return"] = (1.0 + ret.fillna(0.0)).cumprod() - 1.0
    roll_mean = ret.rolling(sharpe_window, min_periods=max(10, sharpe_window // 2)).mean()
    roll_std = ret.rolling(sharpe_window, min_periods=max(10, sharpe_window // 2)).std(ddof=0)
    out["rolling_sharpe"] = np.where(roll_std > 0, (roll_mean / roll_std) * np.sqrt(252.0), np.nan)
    return out


def add_bollinger_bands(
    df: pd.DataFrame,
    window: int = 20,
    num_std: float = 2.0,
    bandwidth_rank_window: int = 60,
    price_col: str = "close",
) -> pd.DataFrame:
    """Add Bollinger Bands, bandwidth, %B, and rolling bandwidth percentile rank."""
    out = df.copy()
    price = out[price_col].astype(float)
    mid = price.rolling(window, min_periods=window).mean()
    std = price.rolling(window, min_periods=window).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    band_width = np.where(mid > 0, (upper - lower) / mid, np.nan)
    pct_b = np.where((upper - lower) > 0, (price - lower) / (upper - lower), np.nan)

    out["bb_mid"] = mid
    out["bb_upper"] = upper
    out["bb_lower"] = lower
    out["bb_bandwidth"] = band_width
    out["bb_pct_b"] = pct_b
    out["bb_bw_rank"] = (
        pd.Series(band_width, index=out.index)
        .rolling(bandwidth_rank_window, min_periods=max(20, bandwidth_rank_window // 2))
        .rank(pct=True)
    )
    return out


def add_ichimoku(
    df: pd.DataFrame,
    tenkan: int = 9,
    kijun: int = 26,
    senkou_b: int = 52,
    displacement: int = 26,
) -> pd.DataFrame:
    """Add Ichimoku Kinko Hyo lines and cloud state.

    Important anti-lookahead convention:
    - `senkou_span_a` and `senkou_span_b` are shifted FORWARD by `displacement`
      so their value at bar `t` uses only data available on or before `t - displacement`.
    - `chikou_plot` is shifted BACKWARD by `displacement` for visual chart plotting ONLY.
    - Signal rules should use `chikou_above_past_price` (compares current close[t]
      against close[t - displacement]), which has zero lookahead.
    """
    out = df.copy()
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    close = out["close"].astype(float)

    tenkan_line = (high.rolling(tenkan, min_periods=tenkan).max() + low.rolling(tenkan, min_periods=tenkan).min()) / 2.0
    kijun_line = (high.rolling(kijun, min_periods=kijun).max() + low.rolling(kijun, min_periods=kijun).min()) / 2.0
    raw_span_a = (tenkan_line + kijun_line) / 2.0
    raw_span_b = (
        high.rolling(senkou_b, min_periods=senkou_b).max()
        + low.rolling(senkou_b, min_periods=senkou_b).min()
    ) / 2.0

    span_a = raw_span_a.shift(displacement)
    span_b = raw_span_b.shift(displacement)
    cloud_top = np.maximum(span_a, span_b)
    cloud_bottom = np.minimum(span_a, span_b)

    out["tenkan_sen"] = tenkan_line
    out["kijun_sen"] = kijun_line
    out["senkou_span_a"] = span_a
    out["senkou_span_b"] = span_b
    out["senkou_span_a_leading"] = raw_span_a  # current leading edge (for forward cloud plotting)
    out["senkou_span_b_leading"] = raw_span_b
    out["chikou_plot"] = close.shift(-displacement)  # visual plotting only!
    out["chikou_above_past_price"] = close > close.shift(displacement)
    out["cloud_top"] = cloud_top
    out["cloud_bottom"] = cloud_bottom
    out["cloud_bullish"] = span_a > span_b

    price_vs_cloud = np.where(
        pd.isna(cloud_top) | pd.isna(cloud_bottom),
        "unknown",
        np.where(close > cloud_top, "above", np.where(close < cloud_bottom, "below", "inside")),
    )
    out["price_vs_cloud"] = price_vs_cloud
    return out


def add_volume_and_volatility(
    df: pd.DataFrame,
    rvol_window: int = 20,
    atr_window: int = 14,
) -> pd.DataFrame:
    """Add moving averages, relative volume (RVOL), up/down volume ratio, and ATR."""
    out = df.copy()
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    close = out["close"].astype(float)
    vol = out["volume"].astype(float)

    out["ema_10"] = close.ewm(span=10, adjust=False, min_periods=10).mean()
    out["ema_20"] = close.ewm(span=20, adjust=False, min_periods=20).mean()
    out["sma_50"] = close.rolling(50, min_periods=50).mean()
    out["sma_200"] = close.rolling(200, min_periods=200).mean()

    # Baseline volume excludes the current bar so a spike doesn't dilute its own RVOL
    vol_baseline = vol.shift(1).rolling(rvol_window, min_periods=max(5, rvol_window // 2)).mean()
    out["vol_sma_20"] = vol_baseline
    out["rvol"] = np.where(vol_baseline > 0, vol / vol_baseline, np.nan)

    prev_close = close.shift(1)
    up_vol = np.where(close >= prev_close, vol, 0.0)
    dn_vol = np.where(close < prev_close, vol, 0.0)
    up_sum = pd.Series(up_vol, index=out.index).rolling(10, min_periods=5).sum()
    dn_sum = pd.Series(dn_vol, index=out.index).rolling(10, min_periods=5).sum()
    out["up_down_vol_ratio_10"] = np.where(dn_sum > 0, up_sum / dn_sum, np.where(up_sum > 0, 5.0, np.nan))

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()
    out["atr_14"] = atr
    out["atr_pct"] = np.where(close > 0, atr / close, np.nan)
    return out


def compute_all_indicators(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Compute the full Derek Banas + momentum indicator stack on a single-ticker DataFrame."""
    cfg = cfg or {}
    bb = cfg.get("bollinger", {})
    ichi = cfg.get("ichimoku", {})
    vol = cfg.get("volume", {})

    out = add_returns(df, sharpe_window=int(cfg.get("sharpe_window", 60)))
    out = add_bollinger_bands(
        out,
        window=int(bb.get("window", 20)),
        num_std=float(bb.get("num_std", 2.0)),
        bandwidth_rank_window=int(bb.get("bandwidth_rank_window", 60)),
    )
    out = add_ichimoku(
        out,
        tenkan=int(ichi.get("tenkan", 9)),
        kijun=int(ichi.get("kijun", 26)),
        senkou_b=int(ichi.get("senkou_b", 52)),
        displacement=int(ichi.get("displacement", 26)),
    )
    out = add_volume_and_volatility(
        out,
        rvol_window=int(vol.get("rvol_window", 20)),
        atr_window=int(cfg.get("atr_window", 14)),
    )
    return out
