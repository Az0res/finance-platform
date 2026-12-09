"""Best-effort live context fetchers for ad-hoc single-ticker AI research.

Every fetcher is timeout-bounded and degrades gracefully so a rate-limited source
(e.g. Reddit or Google Trends) never breaks the research panel.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote_plus

import duckdb
import requests

from platform_core.config import AppConfig
from platform_core.indicators import compute_all_indicators

log = logging.getLogger("platform.research.fetchers")

USER_AGENT = "finance-platform/0.1 (personal single-user research tool)"


def fetch_reddit_mentions(ticker: str, limit: int = 8, timeout: float = 6.0) -> dict[str, Any]:
    """Fetch recent Reddit posts mentioning the ticker across finance/meme subreddits."""
    subreddits = "wallstreetbets+stocks+shortsqueeze+pennystocks+investing"
    base_sym = ticker.split(".")[0]
    query = f'"{base_sym}" OR "${base_sym}"'
    url = (
        f"https://www.reddit.com/r/{subreddits}/search.json"
        f"?q={quote_plus(query)}&restrict_sr=1&sort=new&t=week&limit={limit}"
    )
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        if resp.status_code != 200:
            return {"status": f"http_{resp.status_code}", "posts": []}
        children = resp.json().get("data", {}).get("children", [])
        posts = []
        for item in children:
            d = item.get("data", {})
            posts.append(
                {
                    "subreddit": d.get("subreddit", ""),
                    "title": d.get("title", ""),
                    "score": int(d.get("score", 0) or 0),
                    "num_comments": int(d.get("num_comments", 0) or 0),
                    "created_utc": datetime.fromtimestamp(
                        float(d.get("created_utc", 0) or 0), tz=timezone.utc
                    ).strftime("%Y-%m-%d %H:%M UTC"),
                    "url": f"https://www.reddit.com{d.get('permalink', '')}",
                }
            )
        return {"status": "ok", "posts": posts}
    except Exception as exc:
        log.debug("Reddit fetch failed for %s: %s", ticker, exc)
        return {"status": "unavailable", "error": str(exc), "posts": []}


def fetch_yahoo_news(ticker: str, limit: int = 8) -> dict[str, Any]:
    """Fetch recent Yahoo Finance news items for a ticker."""
    try:
        import yfinance as yf

        raw_news = yf.Ticker(ticker).news or []
        items = []
        for entry in raw_news[:limit]:
            content = entry.get("content", entry)
            title = content.get("title") or entry.get("title") or ""
            provider = (
                (content.get("provider") or {}).get("displayName")
                or entry.get("publisher")
                or ""
            )
            link = (
                (content.get("canonicalUrl") or {}).get("url")
                or entry.get("link")
                or ""
            )
            pub_date = content.get("pubDate") or ""
            if title:
                items.append(
                    {
                        "title": title,
                        "publisher": provider,
                        "published": pub_date,
                        "url": link,
                    }
                )
        return {"status": "ok", "articles": items}
    except Exception as exc:
        log.debug("Yahoo news fetch failed for %s: %s", ticker, exc)
        return {"status": "unavailable", "error": str(exc), "articles": []}


def fetch_google_trends_info(ticker: str, company_name: str = "") -> dict[str, Any]:
    """Provide Google Trends explore link and best-effort Google News RSS buzz count."""
    base_sym = ticker.split(".")[0]
    term = f"{base_sym} stock"
    explore_url = f"https://trends.google.com/trends/explore?date=today%201-m&q={quote_plus(term)}"
    rss_url = f"https://news.google.com/rss/search?q={quote_plus(term)}&hl=en-US&gl=US&ceid=US:en"
    headlines: list[str] = []
    status = "link_only"
    try:
        resp = requests.get(rss_url, headers={"User-Agent": USER_AGENT}, timeout=6.0)
        if resp.status_code == 200 and "<item>" in resp.text:
            import xml.etree.ElementTree as ET

            root = ET.fromstring(resp.text)
            for item in root.findall(".//item")[:6]:
                t = item.findtext("title")
                if t:
                    headlines.append(t)
            status = "ok"
    except Exception as exc:
        log.debug("Google news RSS failed for %s: %s", ticker, exc)

    return {
        "status": status,
        "query": term,
        "company_name": company_name,
        "explore_url": explore_url,
        "recent_web_headlines": headlines,
    }


def fetch_options_snapshot(ticker: str) -> dict[str, Any]:
    """Optional nearest-expiry US options snapshot (call/put volume ratio & IV)."""
    if "." in ticker:
        return {"status": "non_us_skipped"}
    try:
        import yfinance as yf

        tk = yf.Ticker(ticker)
        expiries = list(tk.options or [])
        if not expiries:
            return {"status": "no_options"}
        nearest = expiries[0]
        chain = tk.option_chain(nearest)
        calls = chain.calls
        puts = chain.puts
        call_vol = int(calls["volume"].fillna(0).sum()) if not calls.empty else 0
        put_vol = int(puts["volume"].fillna(0).sum()) if not puts.empty else 0
        call_oi = int(calls["openInterest"].fillna(0).sum()) if not calls.empty else 0
        put_oi = int(puts["openInterest"].fillna(0).sum()) if not puts.empty else 0
        cp_ratio = round(call_vol / put_vol, 2) if put_vol > 0 else (float(call_vol) if call_vol > 0 else 0.0)
        med_iv = round(float(calls["impliedVolatility"].dropna().median()) * 100.0, 1) if not calls.empty and calls["impliedVolatility"].notna().any() else None
        top_call = None
        if not calls.empty and calls["volume"].fillna(0).max() > 0:
            row = calls.sort_values("volume", ascending=False).iloc[0]
            top_call = {
                "strike": float(row["strike"]),
                "volume": int(row["volume"] or 0),
                "open_interest": int(row["openInterest"] or 0),
            }
        return {
            "status": "ok",
            "nearest_expiry": nearest,
            "call_volume": call_vol,
            "put_volume": put_vol,
            "call_put_vol_ratio": cp_ratio,
            "call_oi": call_oi,
            "put_oi": put_oi,
            "median_call_iv_pct": med_iv,
            "top_call_contract": top_call,
        }
    except Exception as exc:
        log.debug("Options fetch failed for %s: %s", ticker, exc)
        return {"status": "unavailable", "error": str(exc)}


def gather_ticker_context(
    ticker: str,
    cfg: AppConfig,
    include_options: bool = True,
    fetch_live: bool = True,
) -> dict[str, Any]:
    """Assemble local market/indicator snapshot + live Reddit/news/Trends/options context."""
    local_snapshot: dict[str, Any] = {"ticker": ticker}
    if cfg.paths.meta_parquet.is_file() and cfg.paths.daily_parquet.is_file():
        mem = duckdb.connect(":memory:")
        meta_df = mem.execute(
            f"SELECT * FROM read_parquet('{cfg.paths.meta_parquet}') WHERE ticker = ?",
            [ticker],
        ).df()
        bars_df = mem.execute(
            f"SELECT * FROM read_parquet('{cfg.paths.daily_parquet}') WHERE ticker = ? ORDER BY date",
            [ticker],
        ).df()
        mem.close()

        if not meta_df.empty:
            m = meta_df.iloc[0].to_dict()
            local_snapshot.update(
                {
                    "name": m.get("name") or m.get("short_name") or ticker,
                    "market": m.get("market"),
                    "currency": m.get("currency"),
                    "market_cap": None if m.get("market_cap") != m.get("market_cap") else m.get("market_cap"),
                    "market_cap_tier": m.get("market_cap_tier"),
                    "float_shares": None if m.get("float_shares") != m.get("float_shares") else m.get("float_shares"),
                    "short_percent_of_float": (
                        None if m.get("short_percent_of_float") != m.get("short_percent_of_float") else m.get("short_percent_of_float")
                    ),
                    "sector": m.get("sector"),
                    "industry": m.get("industry"),
                }
            )
        if not bars_df.empty:
            ind = compute_all_indicators(bars_df, cfg.indicators)
            last = ind.iloc[-1]
            ret_5d = (float(ind["close"].iloc[-1]) / float(ind["close"].iloc[-6]) - 1.0) if len(ind) >= 6 else 0.0
            local_snapshot.update(
                {
                    "latest_date": str(last["date"])[:10],
                    "latest_close": round(float(last["close"]), 4),
                    "daily_return_pct": round(float(last.get("daily_return", 0.0) or 0.0) * 100.0, 2),
                    "return_5d_pct": round(ret_5d * 100.0, 2),
                    "rvol": round(float(last.get("rvol", 0.0) or 0.0), 2),
                    "price_vs_cloud": str(last.get("price_vs_cloud", "unknown")),
                    "bb_bw_rank": (
                        round(float(last["bb_bw_rank"]), 3)
                        if last.get("bb_bw_rank") == last.get("bb_bw_rank")
                        else None
                    ),
                }
            )

    if not fetch_live:
        return {
            "market_snapshot": local_snapshot,
            "reddit": {"status": "offline_skipped", "posts": []},
            "yahoo_news": {"status": "offline_skipped", "articles": []},
            "google_trends": {"status": "offline_skipped", "recent_web_headlines": []},
            "options": {"status": "offline_skipped"},
        }

    return {
        "market_snapshot": local_snapshot,
        "reddit": fetch_reddit_mentions(ticker),
        "yahoo_news": fetch_yahoo_news(ticker),
        "google_trends": fetch_google_trends_info(ticker, str(local_snapshot.get("name", ""))),
        "options": fetch_options_snapshot(ticker) if include_options else {"status": "skipped"},
    }
