"""Pluggable LLM providers for ad-hoc ticker research & sentiment synthesis.

Supported providers (configured via `LLM_PROVIDER` in .env):
  - `gemini`    (default, low-cost Gemini Flash via `google-genai`)
  - `openai`    (OpenAI Chat Completions REST API)
  - `anthropic` (Anthropic Messages REST API)
  - `ollama`    (local Ollama server, e.g. Desktop RTX 5060)
  - `heuristic` (zero-cost offline fallback when no API key is set)
"""
from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from typing import Any

import requests

SYSTEM_PROMPT = """You are a concise equity & meme-stock research assistant for a single manual swing trader.
Given market metrics plus live Reddit, news, web buzz, and optional options context, return ONLY valid JSON with:
{
  "sentiment_label": "bullish" | "mixed" | "bearish" | "hype_extreme" | "neutral",
  "hype_score": <number 1-10>,
  "summary_md": "<concise 3-5 bullet markdown synthesis covering chatter, catalysts, options/short-squeeze angle, and key takeaway>",
  "catalysts": ["<short catalyst>", ...],
  "risks": ["<short risk (e.g. dilution, pump fade, low liquidity)>", ...]
}
Be factual and skeptical of hype. Explicitly note when social/news coverage is thin."""


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    return json.loads(cleaned)


class BaseLLMProvider(ABC):
    provider_name: str
    model_name: str

    @abstractmethod
    def synthesize(self, ticker: str, context: dict[str, Any]) -> dict[str, Any]:
        """Return structured sentiment JSON dict."""


class HeuristicFallbackProvider(BaseLLMProvider):
    provider_name = "heuristic"
    model_name = "local-rules-v1"

    def synthesize(self, ticker: str, context: dict[str, Any]) -> dict[str, Any]:
        snap = context.get("market_snapshot", {})
        reddit_posts = context.get("reddit", {}).get("posts", [])
        news = context.get("yahoo_news", {}).get("articles", [])
        web_headlines = context.get("google_trends", {}).get("recent_web_headlines", [])
        opts = context.get("options", {})

        rvol = float(snap.get("rvol") or 0.0)
        ret_5d = float(snap.get("return_5d_pct") or 0.0)
        short_pct = snap.get("short_percent_of_float")
        n_social = len(reddit_posts) + len(web_headlines)

        hype = 2.0
        if rvol >= 2.5:
            hype += 2.5
        elif rvol >= 1.5:
            hype += 1.0
        if len(reddit_posts) >= 4:
            hype += 2.5
        elif len(reddit_posts) >= 1:
            hype += 1.0
        if short_pct and float(short_pct) >= 0.15:
            hype += 1.5
        if opts.get("status") == "ok" and float(opts.get("call_put_vol_ratio") or 0.0) >= 2.0:
            hype += 1.5
        hype = round(min(10.0, hype), 1)

        if ret_5d >= 10.0 and hype >= 6.5:
            label = "hype_extreme"
        elif ret_5d >= 3.0 or rvol >= 2.0:
            label = "bullish"
        elif ret_5d <= -8.0:
            label = "bearish"
        elif n_social > 0 or len(news) > 0:
            label = "mixed"
        else:
            label = "neutral"

        catalysts = [a["title"] for a in news[:3]] or [p["title"] for p in reddit_posts[:3]]
        if not catalysts:
            catalysts = ["No fresh news/Reddit catalysts detected in the last 7 days."]

        risks = []
        if snap.get("market_cap_tier") in {"micro", "small"}:
            risks.append("Small/micro-cap volatility and potential offering/dilution risk.")
        if short_pct and float(short_pct) >= 0.15:
            risks.append(f"High short interest ({float(short_pct):.0%} of float) can trigger violent two-way whipsaws.")
        if not reddit_posts and not news:
            risks.append("Thin online coverage — verify liquidity and spread before manual entry.")

        bullets = [
            f"- **Market Snapshot:** Close `{snap.get('latest_close', 'n/a')}` ({snap.get('currency', '')}), "
            f"5d move `{ret_5d:+.1f}%`, RVOL `{rvol:.1f}x`, Ichimoku `{snap.get('price_vs_cloud', 'unknown')}`.",
            f"- **Social & News Buzz:** `{len(reddit_posts)}` recent Reddit post(s), `{len(news)}` Yahoo Finance headline(s), "
            f"`{len(web_headlines)}` Google News item(s).",
        ]
        if opts.get("status") == "ok":
            bullets.append(
                f"- **Options ({opts.get('nearest_expiry')}):** Calls `{opts.get('call_volume')}` vs Puts `{opts.get('put_volume')}` "
                f"(C/P ratio `{opts.get('call_put_vol_ratio')}`, median IV `{opts.get('median_call_iv_pct')}%`)."
            )
        bullets.append(
            "- *Note: Running in zero-cost local heuristic mode. Set `GEMINI_API_KEY`, `OPENAI_API_KEY`, "
            "`ANTHROPIC_API_KEY`, or `OLLAMA_BASE_URL` in `.env` for full LLM synthesis.*"
        )
        return {
            "sentiment_label": label,
            "hype_score": hype,
            "summary_md": "\n".join(bullets),
            "catalysts": catalysts,
            "risks": risks,
        }


class GeminiProvider(BaseLLMProvider):
    provider_name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        self.api_key = api_key
        self.model_name = model

    def synthesize(self, ticker: str, context: dict[str, Any]) -> dict[str, Any]:
        from google import genai

        client = genai.Client(api_key=self.api_key)
        prompt = f"{SYSTEM_PROMPT}\n\nTicker: {ticker}\nContext JSON:\n{json.dumps(context, default=str)[:12000]}"
        resp = client.models.generate_content(model=self.model_name, contents=prompt)
        return _extract_json(resp.text or "{}")


class OpenAIProvider(BaseLLMProvider):
    provider_name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        self.api_key = api_key
        self.model_name = model

    def synthesize(self, ticker: str, context: dict[str, Any]) -> dict[str, Any]:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={
                "model": self.model_name,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Ticker: {ticker}\nContext JSON:\n{json.dumps(context, default=str)[:12000]}"},
                ],
                "temperature": 0.2,
            },
            timeout=30,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
        return _extract_json(text)


class AnthropicProvider(BaseLLMProvider):
    provider_name = "anthropic"

    def __init__(self, api_key: str, model: str = "claude-3-5-haiku-latest") -> None:
        self.api_key = api_key
        self.model_name = model

    def synthesize(self, ticker: str, context: dict[str, Any]) -> dict[str, Any]:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model_name,
                "max_tokens": 900,
                "system": SYSTEM_PROMPT,
                "messages": [
                    {"role": "user", "content": f"Ticker: {ticker}\nContext JSON:\n{json.dumps(context, default=str)[:12000]}"}
                ],
            },
            timeout=30,
        )
        resp.raise_for_status()
        text = resp.json()["content"][0]["text"]
        return _extract_json(text)


class OllamaProvider(BaseLLMProvider):
    provider_name = "ollama"

    def __init__(self, base_url: str, model: str = "llama3.1:8b") -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model

    def synthesize(self, ticker: str, context: dict[str, Any]) -> dict[str, Any]:
        resp = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model_name,
                "format": "json",
                "stream": False,
                "prompt": f"{SYSTEM_PROMPT}\n\nTicker: {ticker}\nContext JSON:\n{json.dumps(context, default=str)[:10000]}",
            },
            timeout=60,
        )
        resp.raise_for_status()
        return _extract_json(resp.json().get("response", "{}"))


def resolve_provider(provider_override: str | None = None) -> BaseLLMProvider:
    """Pick the configured LLM provider, falling back cleanly to local heuristic mode if no key is set."""
    choice = (provider_override or os.environ.get("LLM_PROVIDER", "gemini")).strip().lower()
    model = os.environ.get("LLM_MODEL", "").strip()

    if choice == "gemini":
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if key:
            return GeminiProvider(key, model=model or "gemini-2.5-flash")
    elif choice == "openai":
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if key:
            return OpenAIProvider(key, model=model or "gpt-4o-mini")
    elif choice == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if key:
            return AnthropicProvider(key, model=model or "claude-3-5-haiku-latest")
    elif choice == "ollama":
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").strip()
        return OllamaProvider(base_url, model=model or "llama3.1:8b")

    return HeuristicFallbackProvider()
