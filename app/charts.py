"""Derek Banas-style interactive Plotly candlestick charts with Bollinger Bands & Ichimoku Cloud."""
from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Enables mouse-wheel zoom directly on the chart instead of scrolling the page
PLOTLY_CONFIG: dict[str, Any] = {
    "scrollZoom": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


def build_price_chart(
    df: pd.DataFrame,
    ticker: str,
    show_bollinger: bool = True,
    show_ichimoku: bool = True,
    show_emas: bool = True,
    show_chikou: bool = False,
    signal: dict[str, Any] | None = None,
    after_action: dict[str, Any] | None = None,
    title_suffix: str = "Daily",
) -> go.Figure:
    """Build a 2-panel Plotly chart: OHLCV candlesticks + overlays on top, Volume/RVOL below."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.76, 0.24],
    )

    if df.empty:
        fig.update_layout(title=f"{ticker} ({title_suffix}) — No data")
        return fig

    x = pd.to_datetime(df["date"])

    # Ichimoku Cloud (plotted behind candlesticks for visual clarity)
    if show_ichimoku and {"senkou_span_a", "senkou_span_b"} <= set(df.columns):
        span_a = df["senkou_span_a"]
        span_b = df["senkou_span_b"]
        fig.add_trace(
            go.Scatter(
                x=x,
                y=span_a,
                name="Senkou A",
                line=dict(color="rgba(46, 204, 113, 0.55)", width=1),
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=span_b,
                name="Senkou B (Cloud)",
                line=dict(color="rgba(231, 76, 60, 0.55)", width=1),
                fill="tonexty",
                fillcolor="rgba(46, 204, 113, 0.14)",
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        if "tenkan_sen" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=df["tenkan_sen"],
                    name="Tenkan-sen (9)",
                    line=dict(color="#2980b9", width=1.2),
                ),
                row=1,
                col=1,
            )
        if "kijun_sen" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=df["kijun_sen"],
                    name="Kijun-sen (26)",
                    line=dict(color="#c0392b", width=1.4),
                ),
                row=1,
                col=1,
            )
        if show_chikou and "chikou_plot" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=df["chikou_plot"],
                    name="Chikou (visual)",
                    line=dict(color="#8e44ad", width=1, dash="dot"),
                ),
                row=1,
                col=1,
            )

    # Bollinger Bands
    if show_bollinger and {"bb_upper", "bb_mid", "bb_lower"} <= set(df.columns):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=df["bb_upper"],
                name="BB Upper",
                line=dict(color="rgba(52, 152, 219, 0.7)", width=1, dash="dash"),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=df["bb_lower"],
                name="BB Lower",
                line=dict(color="rgba(52, 152, 219, 0.7)", width=1, dash="dash"),
                fill="tonexty",
                fillcolor="rgba(52, 152, 219, 0.06)",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=df["bb_mid"],
                name="BB Mid (20)",
                line=dict(color="#3498db", width=1.1),
            ),
            row=1,
            col=1,
        )

    # EMAs
    if show_emas and "ema_10" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=df["ema_10"],
                name="EMA 10",
                line=dict(color="#f39c12", width=1.1),
            ),
            row=1,
            col=1,
        )

    # Candlesticks
    fig.add_trace(
        go.Candlestick(
            x=x,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="Price",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
        ),
        row=1,
        col=1,
    )

    # Signal Entry / Stop / Scale-out markers
    if signal:
        trig_ts = pd.to_datetime(signal["triggered_at"])
        entry_px = float(signal["entry_price"])
        fig.add_trace(
            go.Scatter(
                x=[trig_ts],
                y=[entry_px],
                mode="markers+text",
                name=f"Entry ({signal.get('trigger_type', '')})",
                marker=dict(symbol="triangle-up", size=14, color="#00c853", line=dict(color="black", width=1)),
                text=[f"BUY {entry_px:.2f}"],
                textposition="top center",
            ),
            row=1,
            col=1,
        )
        raw_plan = signal.get("exit_plan_json")
        if raw_plan:
            plan = json.loads(raw_plan) if isinstance(raw_plan, str) else raw_plan
            if plan.get("initial_stop_price"):
                fig.add_hline(
                    y=float(plan["initial_stop_price"]),
                    line_dash="dot",
                    line_color="#e74c3c",
                    annotation_text=f"Init Stop {plan['initial_stop_price']:.2f}",
                    row=1,
                    col=1,
                )
            tiers = plan.get("scale_out_tiers") or []
            if tiers:
                for idx_t, tier in enumerate(tiers, start=1):
                    tp = float(tier["target_price"])
                    pct = float(tier["target_pct"])
                    frac = float(tier["fraction"])
                    fig.add_hline(
                        y=tp,
                        line_dash="dot",
                        line_color="#2ecc71",
                        annotation_text=f"Scale T{idx_t} (+{pct:.0%}, {frac:.0%}) {tp:.2f}",
                        row=1,
                        col=1,
                    )
            elif plan.get("scale_out_target_price") and float(plan.get("scale_out_fraction", 0.0) or 0.0) > 0:
                fig.add_hline(
                    y=float(plan["scale_out_target_price"]),
                    line_dash="dot",
                    line_color="#2ecc71",
                    annotation_text=f"Scale-Out {plan['scale_out_target_price']:.2f}",
                    row=1,
                    col=1,
                )

    if after_action:
        exit_ts = pd.to_datetime(after_action["exit_at"])
        exit_px = float(after_action["exit_price"])
        fig.add_trace(
            go.Scatter(
                x=[exit_ts],
                y=[exit_px],
                mode="markers+text",
                name=f"Exit ({after_action.get('exit_reason', '')})",
                marker=dict(symbol="triangle-down", size=14, color="#ff5252", line=dict(color="black", width=1)),
                text=[f"EXIT {exit_px:.2f} ({float(after_action.get('return_pct', 0)):+.1f}%)"],
                textposition="bottom center",
            ),
            row=1,
            col=1,
        )

    # Volume bars
    vol_colors = [
        "#26a69a" if c >= o else "#ef5350"
        for o, c in zip(df["open"], df["close"])
    ]
    fig.add_trace(
        go.Bar(
            x=x,
            y=df["volume"],
            name="Volume",
            marker_color=vol_colors,
            opacity=0.65,
        ),
        row=2,
        col=1,
    )
    if "vol_sma_20" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=df["vol_sma_20"],
                name="Vol SMA 20",
                line=dict(color="#95a5a6", width=1.2),
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        title=dict(text=f"{ticker} — {title_suffix}", y=0.97, x=0.01, xanchor="left"),
        xaxis_rangeslider_visible=False,
        dragmode="zoom",
        height=660,
        margin=dict(l=40, r=20, t=56, b=95),
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0),
        template="plotly_dark",
    )
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    return fig
