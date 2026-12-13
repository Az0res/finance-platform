"""Automatic hypothetical exit simulator and After-Action Report writer.

Models four configurable exit guards (with optional per-strategy overrides):
  1. Capped ATR trailing stop loss (ratchets upward with peak price)
  2. Single- or multi-tier scale-out on the way up (partial exits + breakeven/profit lock)
  3. Optional momentum-failure exit (close below Ichimoku Kijun-sen or Bollinger mid-band)
  4. Max holding window (time stop after N trading days)
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import duckdb
import pandas as pd

from platform_core.config import AppConfig
from platform_core.db import connect_db
from platform_core.indicators import compute_all_indicators

log = logging.getLogger("platform.exits")


@dataclass(frozen=True)
class ExitOutcome:
    exit_at: datetime
    exit_price: float
    exit_reason: str
    return_pct: float
    holding_hours: float
    mfe_pct: float
    mae_pct: float
    scaled_out: bool


def _to_datetime(val: Any) -> datetime:
    ts = pd.Timestamp(val)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.to_pydatetime()


def _parse_scale_out_tiers(exit_cfg: dict[str, Any]) -> list[tuple[float, float]]:
    """Return sorted list of (target_pct, fraction) pairs."""
    raw_tiers = exit_cfg.get("scale_out_tiers")
    if raw_tiers:
        tiers = [(float(t[0]), float(t[1])) for t in raw_tiers if float(t[0]) > 0 and float(t[1]) > 0]
        return sorted(tiers, key=lambda x: x[0])
    frac = float(exit_cfg.get("scale_out_fraction", 0.0) or 0.0)
    pct = float(exit_cfg.get("scale_out_target_pct", 0.10) or 0.0)
    if frac > 0 and pct > 0:
        return [(pct, frac)]
    return []


def build_exit_plan(entry_price: float, entry_atr: float | None, exit_cfg: dict[str, Any]) -> dict[str, Any]:
    """Build a human- and machine-readable exit plan stored on triggered signals."""
    atr = float(entry_atr) if (entry_atr is not None and pd.notna(entry_atr) and float(entry_atr) > 0) else entry_price * 0.04
    trail_mult = float(exit_cfg.get("trailing_stop_atr_mult", 2.5))
    max_stop_pct = float(exit_cfg.get("max_stop_loss_pct", 0.06))
    tiers = _parse_scale_out_tiers(exit_cfg)
    post_scale_mult = float(exit_cfg.get("post_scale_trailing_atr_mult", 1.5))
    mom_ind = str(exit_cfg.get("momentum_fail_indicator", "none"))
    max_days = int(exit_cfg.get("max_holding_trading_days", 15))

    atr_stop = entry_price - trail_mult * atr
    pct_stop = entry_price * (1.0 - max_stop_pct) if max_stop_pct > 0 else 0.0
    initial_stop = max(0.01, atr_stop, pct_stop)

    first_pct = tiers[0][0] if tiers else float(exit_cfg.get("scale_out_target_pct", 0.10))
    first_frac = tiers[0][1] if tiers else 0.0
    tiers_info = [
        {"target_pct": pct, "fraction": frac, "target_price": round(entry_price * (1.0 + pct), 4)}
        for pct, frac in tiers
    ]

    return {
        "entry_atr": round(atr, 6),
        "initial_stop_price": round(initial_stop, 4),
        "trailing_stop_atr_mult": trail_mult,
        "max_stop_loss_pct": max_stop_pct,
        "scale_out_target_price": round(entry_price * (1.0 + first_pct), 4),
        "scale_out_target_pct": first_pct,
        "scale_out_fraction": first_frac,
        "scale_out_tiers": tiers_info,
        "post_scale_trailing_atr_mult": post_scale_mult,
        "momentum_fail_indicator": mom_ind,
        "max_holding_trading_days": max_days,
    }


def simulate_exit_over_bars(
    entry_price: float,
    entry_atr: float | None,
    entry_at: datetime,
    future_bars: pd.DataFrame,
    exit_cfg: dict[str, Any],
) -> ExitOutcome | None:
    """Simulate exit rules over bars strictly AFTER entry.

    Returns ExitOutcome if the position closed on or before the last bar in
    `future_bars`, otherwise returns None (position remains open).
    """
    if future_bars.empty or entry_price <= 0:
        return None

    plan = build_exit_plan(entry_price, entry_atr, exit_cfg)
    atr = float(plan["entry_atr"])
    trail_mult = float(plan["trailing_stop_atr_mult"])
    max_stop_pct = float(plan["max_stop_loss_pct"])
    tiers = _parse_scale_out_tiers(exit_cfg)
    post_scale_mult = float(plan["post_scale_trailing_atr_mult"])
    mom_ind = str(plan["momentum_fail_indicator"])
    max_days = int(plan["max_holding_trading_days"])

    mom_ind_clean = mom_ind.strip().lower()
    if mom_ind_clean in {"none", "off", ""}:
        mom_col = None
    elif mom_ind_clean == "kijun":
        mom_col = "kijun_sen"
    else:
        mom_col = "bb_mid"

    stop_price = float(plan["initial_stop_price"])
    peak_price = entry_price
    remaining_weight = 1.0
    realized_contrib = 0.0
    tiers_hit = 0
    mfe_pct = 0.0
    mae_pct = 0.0

    def _blended_return(final_price: float) -> float:
        rem_ret = (final_price / entry_price) - 1.0
        return realized_contrib + remaining_weight * rem_ret

    def _reason_with_scale(base_reason: str) -> str:
        if tiers_hit == 0:
            return base_reason
        if len(tiers) > 1:
            return f"scale_out({tiers_hit})+{base_reason}"
        return f"scale_out+{base_reason}"

    for idx, (_, bar) in enumerate(future_bars.iterrows(), start=1):
        bar_dt = _to_datetime(bar["date"])
        bar_open = float(bar["open"])
        bar_high = float(bar["high"])
        bar_low = float(bar["low"])
        bar_close = float(bar["close"])
        bar_atr = float(bar["atr_14"]) if pd.notna(bar.get("atr_14")) and float(bar["atr_14"]) > 0 else atr

        mfe_pct = max(mfe_pct, (bar_high / entry_price) - 1.0)
        mae_pct = min(mae_pct, (bar_low / entry_price) - 1.0)

        # Conservative ordering: check stop-loss before take-profit on the same bar
        if bar_low <= stop_price:
            fill = min(bar_open, stop_price) if bar_open < stop_price else stop_price
            total_ret = _blended_return(fill)
            hours = max((bar_dt - entry_at).total_seconds() / 3600.0, 24.0 * idx)
            return ExitOutcome(
                exit_at=bar_dt,
                exit_price=round(fill, 6),
                exit_reason=_reason_with_scale("trailing_stop"),
                return_pct=round(total_ret * 100.0, 3),
                holding_hours=round(hours, 1),
                mfe_pct=round(mfe_pct * 100.0, 3),
                mae_pct=round(mae_pct * 100.0, 3),
                scaled_out=tiers_hit > 0,
            )

        # Check tiered scale-outs on the way up (in ascending target order)
        while tiers_hit < len(tiers):
            t_pct, t_frac = tiers[tiers_hit]
            t_price = entry_price * (1.0 + t_pct)
            if bar_high >= t_price and remaining_weight > 0:
                slice_w = min(t_frac, remaining_weight)
                realized_contrib += slice_w * t_pct
                remaining_weight = max(0.0, remaining_weight - slice_w)
                tiers_hit += 1
                peak_price = max(peak_price, bar_high)
                # Move stop to breakeven on Tier 1, and protect Tier 1 price on Tier 2+
                floor_price = entry_price if tiers_hit == 1 else entry_price * (1.0 + tiers[tiers_hit - 2][0])
                stop_price = max(stop_price, floor_price, peak_price - post_scale_mult * bar_atr)
                if remaining_weight <= 1e-9:
                    hours = max((bar_dt - entry_at).total_seconds() / 3600.0, 24.0 * idx)
                    return ExitOutcome(
                        exit_at=bar_dt,
                        exit_price=round(t_price, 6),
                        exit_reason=_reason_with_scale("target_complete"),
                        return_pct=round(realized_contrib * 100.0, 3),
                        holding_hours=round(hours, 1),
                        mfe_pct=round(mfe_pct * 100.0, 3),
                        mae_pct=round(mae_pct * 100.0, 3),
                        scaled_out=True,
                    )
            else:
                break

        # Update trailing stop from new highs
        if bar_high > peak_price:
            peak_price = bar_high
            active_mult = post_scale_mult if tiers_hit > 0 else trail_mult
            atr_trail = peak_price - active_mult * bar_atr
            # Once scaled out on wide-runner strategies, let post_scale_trailing_atr_mult lead
            pct_trail = peak_price * (1.0 - max_stop_pct) if (max_stop_pct > 0 and tiers_hit == 0) else 0.0
            stop_price = max(stop_price, atr_trail, pct_trail)

        # Optional momentum-failure exit on daily close
        if mom_col is not None:
            mom_val = bar.get(mom_col)
            if idx >= 2 and pd.notna(mom_val) and bar_close < float(mom_val):
                total_ret = _blended_return(bar_close)
                hours = max((bar_dt - entry_at).total_seconds() / 3600.0, 24.0 * idx)
                return ExitOutcome(
                    exit_at=bar_dt,
                    exit_price=round(bar_close, 6),
                    exit_reason=_reason_with_scale(f"momentum_failure({mom_ind})"),
                    return_pct=round(total_ret * 100.0, 3),
                    holding_hours=round(hours, 1),
                    mfe_pct=round(mfe_pct * 100.0, 3),
                    mae_pct=round(mae_pct * 100.0, 3),
                    scaled_out=tiers_hit > 0,
                )

        # Check max holding window
        if idx >= max_days:
            total_ret = _blended_return(bar_close)
            hours = max((bar_dt - entry_at).total_seconds() / 3600.0, 24.0 * idx)
            return ExitOutcome(
                exit_at=bar_dt,
                exit_price=round(bar_close, 6),
                exit_reason=_reason_with_scale("max_holding_window"),
                return_pct=round(total_ret * 100.0, 3),
                holding_hours=round(hours, 1),
                mfe_pct=round(mfe_pct * 100.0, 3),
                mae_pct=round(mae_pct * 100.0, 3),
                scaled_out=tiers_hit > 0,
            )

    return None


def update_open_signals(cfg: AppConfig) -> int:
    """Evaluate all open triggered_signals against latest curated daily bars and close finished ones."""
    if not cfg.paths.has_daily_data():
        return 0
    daily_glob = cfg.paths.daily_parquet_glob

    with connect_db(cfg.paths.duckdb_path) as conn:
        open_df = conn.execute(
            """
            SELECT
                ts.signal_id,
                ts.setup_id,
                ts.ticker,
                ts.strategy_id,
                ts.strategy_version,
                ts.triggered_at,
                ts.trigger_type,
                ts.rank,
                ts.entry_price,
                ts.exit_plan_json,
                sc.detected_at AS setup_at
            FROM triggered_signals ts
            LEFT JOIN setup_candidates sc ON ts.setup_id = sc.setup_id
            WHERE ts.status = 'open'
            """
        ).df()

        if open_df.empty:
            return 0

        tickers = sorted(open_df["ticker"].unique().tolist())
        placeholders = ", ".join(f"'{t}'" for t in tickers)
        bars_all = duckdb.connect(":memory:").execute(
            f"""
            SELECT * FROM read_parquet('{daily_glob}')
            WHERE ticker IN ({placeholders})
            ORDER BY ticker, date
            """
        ).df()

        closed_count = 0
        for _, sig in open_df.iterrows():
            ticker = str(sig["ticker"])
            t_bars = bars_all[bars_all["ticker"] == ticker].reset_index(drop=True)
            if t_bars.empty:
                continue
            ind = compute_all_indicators(t_bars, cfg.indicators)
            trig_dt = _to_datetime(sig["triggered_at"])
            future = ind[pd.to_datetime(ind["date"]).dt.date > trig_dt.date()]
            if future.empty:
                continue

            plan = json.loads(sig["exit_plan_json"]) if sig["exit_plan_json"] else {}
            entry_atr = plan.get("entry_atr")
            strat_exit_cfg = cfg.exit_config_for(str(sig["strategy_id"]))
            outcome = simulate_exit_over_bars(
                entry_price=float(sig["entry_price"]),
                entry_atr=entry_atr,
                entry_at=trig_dt,
                future_bars=future,
                exit_cfg=strat_exit_cfg,
            )
            if outcome is None:
                continue

            setup_at = _to_datetime(sig["setup_at"]) if pd.notna(sig["setup_at"]) else None
            conn.execute(
                """
                INSERT OR REPLACE INTO after_action_reports (
                    signal_id, ticker, strategy_id, strategy_version, rank,
                    setup_at, triggered_at, trigger_type, entry_price,
                    exit_at, exit_price, exit_reason, return_pct,
                    holding_hours, mfe_pct, mae_pct, is_historical_prefill
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, FALSE)
                """,
                [
                    sig["signal_id"],
                    ticker,
                    sig["strategy_id"],
                    sig["strategy_version"],
                    sig["rank"],
                    setup_at,
                    trig_dt,
                    sig["trigger_type"],
                    float(sig["entry_price"]),
                    outcome.exit_at,
                    outcome.exit_price,
                    outcome.exit_reason,
                    outcome.return_pct,
                    outcome.holding_hours,
                    outcome.mfe_pct,
                    outcome.mae_pct,
                ],
            )
            conn.execute(
                "UPDATE triggered_signals SET status = 'closed' WHERE signal_id = ?",
                [sig["signal_id"]],
            )
            closed_count += 1

    log.info("Exit check complete: closed %d open signal(s)", closed_count)
    return closed_count
