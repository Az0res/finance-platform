"""Optional Page 6 (Hidden behind Debug Toggle): Stage 2 Latent Setup Monitor & Poll Health."""
from __future__ import annotations

import streamlit as st

from app.data_access import load_active_setups, load_recent_poll_runs
from platform_core.config import AppConfig


def render(cfg: AppConfig) -> None:
    st.title("Setup Monitor (Debug / Research)")
    st.warning(
        "Internal Stage 2 latent setups that are currently **arming** — these have NOT yet fired "
        "a valid pullback or breakout trigger and are intentionally hidden from Triggered Suggestions."
    )

    setups = load_active_setups(cfg)
    st.subheader(f"Active Latent Setups ({len(setups)})")
    if setups.empty:
        st.info("No active Stage 2 setups right now.")
    else:
        cols = [
            "ticker",
            "name",
            "market",
            "market_cap_tier",
            "strategy_id",
            "detected_at",
            "expires_at",
            "setup_rationale",
        ]
        st.dataframe(
            setups[[c for c in cols if c in setups.columns]],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Recent Engine & 15-Min Poll Runs")
    runs = load_recent_poll_runs(cfg, limit=20)
    if runs.empty:
        st.info("No poll runs recorded yet.")
    else:
        st.dataframe(runs, use_container_width=True, hide_index=True)
