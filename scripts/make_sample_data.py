#!/usr/bin/env python3
"""Create a small local sample dataset matching the Raspberry Pi collector layout.

Default mode (`--mode synthetic`) generates deterministic offline data covering
micro/small/mid/large caps, London GBp pence prices, Euronext/Xetra symbols,
the edge-case ticker "NA", an illiquid penny stock, a Bollinger squeeze breakout,
and a post-surge pullback.

Optional `--mode yahoo` downloads real data for a curated ~15-ticker subset via
yfinance into the exact same directory layout.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "sample_data"

SYNTHETIC_SPECS = [
    # (ticker, list_name, exchange, name, isin, currency, market_cap, float_shares, short_pct, base_price, base_vol, pattern)
    ("MEME", "US", "Nasdaq", "Meme Squeeze Corp", "", "USD", 450_000_000, 18_000_000, 0.24, 12.0, 400_000, "squeeze_breakout"),
    ("PUMP", "US", "Nasdaq", "Rocket Pullback Inc", "", "USD", 180_000_000, 12_000_000, 0.19, 6.5, 500_000, "post_surge_pullback"),
    ("SQUE", "US", "NYSE", "Tight Coil Holdings", "", "USD", 1_400_000_000, 45_000_000, 0.14, 22.0, 350_000, "squeeze_only"),
    ("MIDC", "US", "NYSE", "Steady MidCap Co", "", "USD", 6_500_000_000, 150_000_000, 0.04, 48.0, 900_000, "uptrend"),
    ("NA", "US", "Nasdaq", "Nano Labs Ltd", "", "USD", 120_000_000, 10_000_000, 0.08, 4.5, 220_000, "uptrend"),
    ("AAPL", "US", "Nasdaq", "Apple Inc.", "", "USD", 3_500_000_000_000, 15_000_000_000, 0.008, 225.0, 45_000_000, "uptrend"),
    ("DEAD", "US", "Nasdaq", "Illiquid Micro Shell", "", "USD", 15_000_000, 8_000_000, 0.02, 0.35, 12_000, "flat"),
    ("NEWIPO", "US", "Nasdaq", "Fresh IPO Corp", "", "USD", 600_000_000, 20_000_000, 0.05, 15.0, 300_000, "short_history"),
    ("RR.L", "London", "LSE Main Market", "Rolls-Royce Sample PLC", "GB00B63H8491", "GBp", 8_200_000_000, 1_200_000_000, 0.01, 550.0, 2_500_000, "uptrend"),
    ("TIN.L", "London", "LSE Aim", "Small Aim Tin PLC", "GB00BNR45554", "GBp", 210_000_000, 90_000_000, 0.03, 180.0, 450_000, "squeeze_breakout"),
    ("AL2SI.PA", "Euronext", "Euronext Paris", "2CRSI Sample SA", "FR0013341781", "EUR", 320_000_000, 25_000_000, 0.04, 9.5, 280_000, "post_surge_pullback"),
    ("MEGA.PA", "Euronext", "Euronext Paris", "Mega Euro Corp", "FR0000120001", "EUR", 95_000_000_000, 600_000_000, 0.01, 140.0, 3_000_000, "uptrend"),
    ("02H0.DE", "Xetra", "Xetra", "Hexatronic Sample AB", "SE0018040677", "EUR", 780_000_000, 140_000_000, 0.06, 5.8, 320_000, "uptrend"),
]

YAHOO_SAMPLE = {
    "US": ["GME", "AMC", "PLTR", "SOFI", "RKLB", "ASTS", "MARA", "AAPL"],
    "London": ["RR.L", "1SN.L"],
    "Euronext": ["AL2SI.PA", "AIR.PA"],
    "Xetra": ["02H0.DE", "SAP.DE"],
}


def _generate_ohlcv(
    ticker: str,
    base_price: float,
    base_vol: int,
    pattern: str,
    seed: int,
    end_date: date,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_days = 25 if pattern == "short_history" else 260
    dates = pd.bdate_range(end=end_date, periods=n_days)

    returns = rng.normal(0.0005, 0.018, size=n_days)
    vols = rng.lognormal(mean=np.log(base_vol), sigma=0.25, size=n_days)

    if pattern == "uptrend":
        returns += 0.0012
    elif pattern == "flat":
        returns = rng.normal(0.0, 0.008, size=n_days)
    elif pattern == "squeeze_only":
        # Tight Bollinger compression in the last 25 days + accumulation volume
        returns[-25:] = rng.normal(0.0008, 0.0035, size=25)
        vols[-6:-1] *= 2.6
        returns[-5] = 0.008
    elif pattern == "squeeze_breakout":
        # Compression for 25 days, accumulation spike 4 days ago, then breakout on final day
        returns[-26:-1] = rng.normal(0.0006, 0.0035, size=25)
        vols[-5] *= 2.5
        returns[-5] = 0.009
        returns[-1] = 0.085
        vols[-1] *= 4.2
    elif pattern == "post_surge_pullback":
        # Strong surge 5 days ago, 3-day controlled pullback on lower vol, bounce on final day
        returns[-6] = 0.22
        vols[-6] *= 5.0
        returns[-5] = 0.06
        vols[-5] *= 3.0
        returns[-4:-1] = [-0.035, -0.025, -0.015]
        vols[-4:-1] *= 0.75
        returns[-1] = 0.055
        vols[-1] *= 2.2

    close = base_price * np.cumprod(1.0 + returns)
    open_ = np.roll(close, 1) * (1.0 + rng.normal(0.0, 0.004, size=n_days))
    open_[0] = base_price
    spread = np.abs(rng.normal(0.012, 0.005, size=n_days))
    if pattern in {"squeeze_only", "squeeze_breakout"}:
        spread[-25:-1] = 0.004
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)

    if pattern in {"squeeze_breakout", "post_surge_pullback"}:
        # Close near high on trigger bar
        high[-1] = close[-1] * 1.005

    return pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Ticker": ticker,
            "Open": np.round(open_, 6),
            "High": np.round(high, 6),
            "Low": np.round(low, 6),
            "Close": np.round(close, 6),
            "Adj Close": np.round(close, 6),
            "Volume": vols.astype(np.int64),
        }
    )


def _generate_5m_bars(daily_df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Create 5 days of synthetic 5-minute UTC bars matching intraday.py parquet schema."""
    rng = np.random.default_rng(seed + 999)
    recent = daily_df.tail(5)
    rows = []
    for _, day in recent.iterrows():
        dt_base = pd.Timestamp(f"{day['Date']} 14:30:00", tz="UTC")
        bars = 12  # compact 1-hour sample per day for fast local tests
        prices = np.linspace(float(day["Open"]), float(day["Close"]), bars)
        bar_vol = max(int(day["Volume"] // bars), 100)
        for i in range(bars):
            ts = dt_base + pd.Timedelta(minutes=5 * i)
            c = prices[i] * (1.0 + rng.normal(0.0, 0.0015))
            o = prices[i - 1] if i > 0 else float(day["Open"])
            rows.append(
                {
                    "Datetime": ts,
                    "Open": round(float(o), 4),
                    "High": round(float(max(o, c) * 1.002), 4),
                    "Low": round(float(min(o, c) * 0.998), 4),
                    "Close": round(float(c), 4),
                    "Volume": int(bar_vol),
                }
            )
    return pd.DataFrame(rows).set_index("Datetime")


def build_synthetic(root: Path) -> None:
    raw_dir = root / "raw"
    data_dir = raw_dir / "data"
    intraday_dir = raw_dir / "intraday" / "5m"
    info_dir = raw_dir / "info"
    lists_dir = root / "tickers"
    for d in (data_dir, intraday_dir, info_dir, lists_dir):
        d.mkdir(parents=True, exist_ok=True)

    end_date = date(2026, 12, 9)
    lists_by_market: dict[str, list[dict]] = {"US": [], "Euronext": [], "London": [], "Xetra": []}
    info_rows: list[dict] = []

    for idx, spec in enumerate(SYNTHETIC_SPECS):
        (
            ticker, list_name, exchange, name, isin, currency,
            market_cap, float_shares, short_pct, base_price, base_vol, pattern,
        ) = spec

        daily_df = _generate_ohlcv(ticker, base_price, base_vol, pattern, seed=42 + idx, end_date=end_date)
        daily_df.to_csv(data_dir / f"{ticker}.csv", index=False)

        bars_5m = _generate_5m_bars(daily_df, seed=42 + idx)
        t_dir = intraday_dir / ticker
        t_dir.mkdir(parents=True, exist_ok=True)
        for month, grp in bars_5m.groupby(bars_5m.index.strftime("%Y-%m")):
            grp.to_parquet(t_dir / f"{month}.parquet")

        lists_by_market[list_name].append(
            {"Ticker": ticker, "Name": name, "ISIN": isin, "Exchange": exchange}
        )
        info_rows.append(
            {
                "Ticker": ticker,
                "InfoDate": end_date.isoformat(),
                "quoteType": "EQUITY",
                "shortName": name,
                "longName": name,
                "exchange": exchange,
                "currency": currency,
                "financialCurrency": "GBP" if currency == "GBp" else currency,
                "country": "United States" if list_name == "US" else "Europe",
                "sector": "Technology",
                "industry": "Software - Application",
                "fullTimeEmployees": 500,
                "website": f"https://example.com/{ticker.lower()}",
                "marketCap": market_cap,
                "enterpriseValue": int(market_cap * 1.05),
                "sharesOutstanding": int(float_shares * 1.25),
                "floatShares": float_shares,
                "beta": 1.65 if pattern != "flat" else 0.7,
                "heldPercentInsiders": 0.12,
                "heldPercentInstitutions": 0.42,
                "shortPercentOfFloat": short_pct,
            }
        )

    for market, rows in lists_by_market.items():
        pd.DataFrame(rows).to_csv(lists_dir / f"{market}.csv", index=False)

    info_df = pd.DataFrame(info_rows)
    info_df.to_csv(info_dir / "latest.csv", index=False)
    info_df.to_csv(info_dir / "history.csv", index=False)
    print(f"Wrote synthetic sample dataset ({len(SYNTHETIC_SPECS)} tickers) to {root}")


def build_yahoo(root: Path) -> None:
    import yfinance as yf

    raw_dir = root / "raw"
    data_dir = raw_dir / "data"
    info_dir = raw_dir / "info"
    lists_dir = root / "tickers"
    for d in (data_dir, info_dir, lists_dir):
        d.mkdir(parents=True, exist_ok=True)

    info_rows: list[dict] = []
    today = datetime.now(timezone.utc).date().isoformat()
    for market, symbols in YAHOO_SAMPLE.items():
        list_rows = []
        for sym in symbols:
            t = yf.Ticker(sym)
            hist = t.history(period="2y", auto_adjust=False)
            if hist.empty:
                continue
            hist = hist.reset_index()
            hist["Date"] = pd.to_datetime(hist["Date"]).dt.strftime("%Y-%m-%d")
            hist["Ticker"] = sym
            cols = ["Date", "Ticker", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
            if "Adj Close" not in hist.columns:
                hist["Adj Close"] = hist["Close"]
            hist[cols].to_csv(data_dir / f"{sym}.csv", index=False)

            info = t.info or {}
            list_rows.append(
                {
                    "Ticker": sym,
                    "Name": info.get("shortName", sym),
                    "ISIN": "",
                    "Exchange": info.get("exchange", market),
                }
            )
            info_rows.append(
                {
                    "Ticker": sym,
                    "InfoDate": today,
                    "quoteType": info.get("quoteType", "EQUITY"),
                    "shortName": info.get("shortName", sym),
                    "longName": info.get("longName", sym),
                    "exchange": info.get("exchange", market),
                    "currency": info.get("currency", "USD"),
                    "financialCurrency": info.get("financialCurrency", ""),
                    "country": info.get("country", ""),
                    "sector": info.get("sector", ""),
                    "industry": info.get("industry", ""),
                    "marketCap": info.get("marketCap"),
                    "enterpriseValue": info.get("enterpriseValue"),
                    "sharesOutstanding": info.get("sharesOutstanding"),
                    "floatShares": info.get("floatShares"),
                    "beta": info.get("beta"),
                    "heldPercentInsiders": info.get("heldPercentInsiders"),
                    "heldPercentInstitutions": info.get("heldPercentInstitutions"),
                    "shortPercentOfFloat": info.get("shortPercentOfFloat"),
                }
            )
        pd.DataFrame(list_rows).to_csv(lists_dir / f"{market}.csv", index=False)

    info_df = pd.DataFrame(info_rows)
    info_df.to_csv(info_dir / "latest.csv", index=False)
    info_df.to_csv(info_dir / "history.csv", index=False)
    print(f"Wrote live Yahoo sample dataset ({len(info_rows)} tickers) to {root}")


def main() -> None:
    p = argparse.ArgumentParser(description="Generate local sample market data matching the Pi collector layout.")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--mode", choices=("synthetic", "yahoo"), default="synthetic")
    args = p.parse_args()
    if args.mode == "synthetic":
        build_synthetic(args.root)
    else:
        build_yahoo(args.root)


if __name__ == "__main__":
    main()
