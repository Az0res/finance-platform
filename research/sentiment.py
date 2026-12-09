"""Ad-hoc ticker research & sentiment runner with DuckDB history persistence."""
from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from platform_core.config import AppConfig
from platform_core.db import connect_db
from research.fetchers import gather_ticker_context
from research.providers import BaseLLMProvider, HeuristicFallbackProvider, resolve_provider

log = logging.getLogger("platform.research.sentiment")


@dataclass(frozen=True)
class ResearchResult:
    query_id: str
    ticker: str
    signal_id: str | None
    created_at: datetime
    provider: str
    model: str
    sentiment_label: str
    hype_score: float
    summary_md: str
    catalysts: list[str]
    risks: list[str]
    sources: dict[str, Any]


def run_ticker_research(
    ticker: str,
    cfg: AppConfig,
    signal_id: str | None = None,
    include_options: bool = True,
    fetch_live: bool = True,
    provider: BaseLLMProvider | None = None,
    provider_override: str | None = None,
) -> ResearchResult:
    """Gather live social/news/Trends/options context, synthesize sentiment, and persist to DuckDB."""
    context = gather_ticker_context(
        ticker=ticker,
        cfg=cfg,
        include_options=include_options,
        fetch_live=fetch_live,
    )
    llm = provider or resolve_provider(provider_override)
    try:
        parsed = llm.synthesize(ticker, context)
    except Exception as exc:
        log.warning("LLM provider '%s' failed for %s (%s); falling back to heuristic summary", llm.provider_name, ticker, exc)
        llm = HeuristicFallbackProvider()
        parsed = llm.synthesize(ticker, context)

    query_id = uuid.uuid4().hex[:12]
    created_at = datetime.now(timezone.utc).replace(tzinfo=None)

    sentiment_label = str(parsed.get("sentiment_label", "neutral"))
    hype_score = float(parsed.get("hype_score", 5.0) or 5.0)
    summary_md = str(parsed.get("summary_md", ""))
    catalysts = [str(x) for x in (parsed.get("catalysts") or [])]
    risks = [str(x) for x in (parsed.get("risks") or [])]

    sources_summary = {
        "reddit_posts": len(context.get("reddit", {}).get("posts", [])),
        "yahoo_news": len(context.get("yahoo_news", {}).get("articles", [])),
        "google_trends_url": context.get("google_trends", {}).get("explore_url", ""),
        "options_status": context.get("options", {}).get("status", ""),
    }

    with connect_db(cfg.paths.duckdb_path) as conn:
        conn.execute(
            """
            INSERT INTO sentiment_queries (
                query_id, ticker, signal_id, created_at, provider, model,
                sources_json, sentiment_label, hype_score, summary_md,
                catalysts_json, risks_json, raw_context_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                query_id,
                ticker,
                signal_id,
                created_at,
                llm.provider_name,
                llm.model_name,
                json.dumps(sources_summary),
                sentiment_label,
                hype_score,
                summary_md,
                json.dumps(catalysts),
                json.dumps(risks),
                json.dumps(context, default=str),
            ],
        )

    return ResearchResult(
        query_id=query_id,
        ticker=ticker,
        signal_id=signal_id,
        created_at=created_at,
        provider=llm.provider_name,
        model=llm.model_name,
        sentiment_label=sentiment_label,
        hype_score=hype_score,
        summary_md=summary_md,
        catalysts=catalysts,
        risks=risks,
        sources=sources_summary,
    )
