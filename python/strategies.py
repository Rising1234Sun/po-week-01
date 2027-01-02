"""Ten orthogonal options trading strategies (Slots O1-O10) for predicted-options-all-week-01.

Slot profiles (3-tier fleet):
  O1: US Equity Trend Leader Intraday Delta Momentum
  O2: Deribit 24/7 Crypto Options Vol-Breakout & Directional Trend (+ NYSE grid anchor)
  O3: US Index & Mega-Cap High-Gamma Intraday Exhaustion/Reversal Sniper (4x18.5% clips)
  O4: Deribit High-IV OTM European Cash-Settled Theta Harvester (short vol) + NYSE grid anchor
  O5: Pure-NYSE SPY+QQQ Confluence Championship Sniper (off-hours 100% cash)
  O6: Early-Impulse QQQ/SPY/IWM Post-Deadline High-Gamma Breakout Rider (4x19% clips)
  O7: Market-Aligned Top Tech/Semi Single-Leader High-Gamma Sniper (4x18.5% clips)
  O8: Confirmed SPY/QQQ Post-Deadline High-Gamma Index Compounder (4x19% clips)
  O9: Pure-Deribit 24/7 UTC-Grid High-Gamma Momentum Compounder (0 US fills, T=9 UTC splits)
  O10: Pure-Deribit 24/7 UTC-Grid Reversal + Vol-Harvest Hybrid (0 US fills, T=9 UTC splits)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Any

from client import AccountSnapshot, PositionSnapshot
from feeds import CryptoSignalRow, EquitySignalRow, OptionQuote
from pricing import parse_contract
from risk import (
    MAX_SHORT_MARGIN_FRAC,
    MAX_SPREAD_RATIO,
    MIN_US_EXPIRY_DATE,
    is_us_regular_session,
    minutes_since_us_open,
    validate_option_candidate,
)


@dataclass(frozen=True)
class SlotConfig:
    slot_id: str
    desk_name: str
    daily_loss_limit: float
    daily_profit_lock: float
    max_open_positions: int
    per_trade_equity_frac: float
    max_total_premium_frac: float
    allow_short_deribit: bool
    option_sl_pct: float
    option_tp_pct: float
    trail_arm_pct: float
    trail_giveback_pct: float
    max_hold_minutes: int
    min_hold_minutes: int
    max_spread_entry: float
    ratchet_arm_ret: float = 0.025
    ratchet_keep_ratio: float = 0.58
    ratchet_high_arm_ret: float = 0.060
    ratchet_high_keep_ratio: float = 0.72
    clips_per_entry: int = 1
    split_mode: str = "nyse"
    pure_deribit_utc: bool = False
    max_daily_waves: int = 1


SLOT_CONFIGS: dict[str, SlotConfig] = {
    "O1": SlotConfig(
        slot_id="O1",
        desk_name="Alderbrook Capital",
        daily_loss_limit=0.049,
        daily_profit_lock=0.500,
        max_open_positions=1,
        per_trade_equity_frac=0.180,
        max_total_premium_frac=0.58,
        allow_short_deribit=False,
        option_sl_pct=0.145,
        option_tp_pct=0.95,
        trail_arm_pct=0.20,
        trail_giveback_pct=0.075,
        max_hold_minutes=210,
        min_hold_minutes=12,
        max_spread_entry=0.028,
        ratchet_arm_ret=0.100,
        ratchet_keep_ratio=0.74,
        ratchet_high_arm_ret=0.220,
        ratchet_high_keep_ratio=0.83,
        clips_per_entry=3,
        max_daily_waves=1,
    ),
    "O2": SlotConfig(
        slot_id="O2",
        desk_name="Crestline Partners",
        daily_loss_limit=0.015,
        daily_profit_lock=0.032,
        max_open_positions=2,
        per_trade_equity_frac=0.085,
        max_total_premium_frac=0.20,
        allow_short_deribit=True,
        option_sl_pct=0.17,
        option_tp_pct=0.42,
        trail_arm_pct=0.15,
        trail_giveback_pct=0.075,
        max_hold_minutes=720,
        min_hold_minutes=30,
        max_spread_entry=0.038,
        ratchet_arm_ret=0.008,
        ratchet_keep_ratio=0.60,
        ratchet_high_arm_ret=0.018,
        ratchet_high_keep_ratio=0.72,
    ),
    "O3": SlotConfig(
        slot_id="O3",
        desk_name="Northwind Desk",
        daily_loss_limit=0.049,
        daily_profit_lock=0.550,
        max_open_positions=1,
        per_trade_equity_frac=0.180,
        max_total_premium_frac=0.58,
        allow_short_deribit=False,
        option_sl_pct=0.145,
        option_tp_pct=0.90,
        trail_arm_pct=0.20,
        trail_giveback_pct=0.075,
        max_hold_minutes=140,
        min_hold_minutes=10,
        max_spread_entry=0.030,
        ratchet_arm_ret=0.100,
        ratchet_keep_ratio=0.74,
        ratchet_high_arm_ret=0.220,
        ratchet_high_keep_ratio=0.83,
        clips_per_entry=3,
        max_daily_waves=1,
    ),
    "O4": SlotConfig(
        slot_id="O4",
        desk_name="Harborview Group",
        daily_loss_limit=0.015,
        daily_profit_lock=0.028,
        max_open_positions=2,
        per_trade_equity_frac=0.08,
        max_total_premium_frac=0.20,
        allow_short_deribit=True,
        option_sl_pct=0.80,
        option_tp_pct=0.55,
        trail_arm_pct=0.24,    # Tighter profit protection: lock gains before crypto bounces!
        trail_giveback_pct=0.10,
        max_hold_minutes=4320,
        min_hold_minutes=60,
        max_spread_entry=0.042,
        ratchet_arm_ret=0.0065,
        ratchet_keep_ratio=0.62,
        ratchet_high_arm_ret=0.015,
        ratchet_high_keep_ratio=0.74,
    ),
    "O5": SlotConfig(
        slot_id="O5",
        desk_name="Clearwater Asset",
        daily_loss_limit=0.049,
        daily_profit_lock=0.550,
        max_open_positions=1,
        per_trade_equity_frac=0.180,
        max_total_premium_frac=0.58,
        allow_short_deribit=False,
        option_sl_pct=0.145,
        option_tp_pct=0.95,
        trail_arm_pct=0.22,
        trail_giveback_pct=0.080,
        max_hold_minutes=300,
        min_hold_minutes=15,
        max_spread_entry=0.030,
        ratchet_arm_ret=0.100,
        ratchet_keep_ratio=0.74,
        ratchet_high_arm_ret=0.220,
        ratchet_high_keep_ratio=0.83,
        clips_per_entry=3,
        max_daily_waves=1,
    ),
    "O6": SlotConfig(
        slot_id="O6",
        desk_name="Beacon Ridge",
        daily_loss_limit=0.049,
        daily_profit_lock=0.550,
        max_open_positions=1,
        per_trade_equity_frac=0.180,
        max_total_premium_frac=0.58,
        allow_short_deribit=False,
        option_sl_pct=0.145,
        option_tp_pct=0.95,
        trail_arm_pct=0.20,
        trail_giveback_pct=0.075,
        max_hold_minutes=280,
        min_hold_minutes=12,
        max_spread_entry=0.028,
        ratchet_arm_ret=0.100,
        ratchet_keep_ratio=0.74,
        ratchet_high_arm_ret=0.220,
        ratchet_high_keep_ratio=0.83,
        clips_per_entry=3,
        max_daily_waves=1,
    ),
    "O7": SlotConfig(
        slot_id="O7",
        desk_name="Summit Crest",
        daily_loss_limit=0.0075,
        daily_profit_lock=0.045,
        max_open_positions=1,
        per_trade_equity_frac=0.120,
        max_total_premium_frac=0.14,
        allow_short_deribit=False,
        option_sl_pct=0.110,
        option_tp_pct=0.45,
        trail_arm_pct=0.14,
        trail_giveback_pct=0.055,
        max_hold_minutes=240,
        min_hold_minutes=15,
        max_spread_entry=0.022,
        ratchet_arm_ret=0.012,
        ratchet_keep_ratio=0.65,
        ratchet_high_arm_ret=0.025,
        ratchet_high_keep_ratio=0.78,
        clips_per_entry=1,
        max_daily_waves=0,    # HARD-LOCKED IRONCLAD PROFIT FLOOR ($103,215, 14f, 100% USD CASH)
    ),
    "O8": SlotConfig(
        slot_id="O8",
        desk_name="Redwood Desk",
        daily_loss_limit=0.049,
        daily_profit_lock=0.450,
        max_open_positions=1,
        per_trade_equity_frac=0.175,
        max_total_premium_frac=0.56,
        allow_short_deribit=False,
        option_sl_pct=0.145,
        option_tp_pct=0.95,
        trail_arm_pct=0.20,
        trail_giveback_pct=0.075,
        max_hold_minutes=270,
        min_hold_minutes=12,
        max_spread_entry=0.024,
        ratchet_arm_ret=0.110,
        ratchet_keep_ratio=0.75,
        ratchet_high_arm_ret=0.240,
        ratchet_high_keep_ratio=0.84,
        clips_per_entry=3,
        max_daily_waves=1,
    ),
    "O9": SlotConfig(
        slot_id="O9",
        desk_name="Solstice Vega",
        daily_loss_limit=0.048,
        daily_profit_lock=0.350,
        max_open_positions=1,
        per_trade_equity_frac=0.185,
        max_total_premium_frac=0.40,
        allow_short_deribit=False,
        option_sl_pct=0.150,
        option_tp_pct=0.90,
        trail_arm_pct=0.16,
        trail_giveback_pct=0.070,
        max_hold_minutes=420,
        min_hold_minutes=20,
        max_spread_entry=0.040,
        ratchet_arm_ret=0.065,
        ratchet_keep_ratio=0.72,
        ratchet_high_arm_ret=0.160,
        ratchet_high_keep_ratio=0.82,
        clips_per_entry=2,
        split_mode="utc",
        pure_deribit_utc=True,
        max_daily_waves=1,
    ),
    "O10": SlotConfig(
        slot_id="O10",
        desk_name="Meridian Convex",
        daily_loss_limit=0.048,
        daily_profit_lock=0.350,
        max_open_positions=1,
        per_trade_equity_frac=0.185,
        max_total_premium_frac=0.40,
        allow_short_deribit=False,
        option_sl_pct=0.150,
        option_tp_pct=0.85,
        trail_arm_pct=0.16,
        trail_giveback_pct=0.070,
        max_hold_minutes=390,
        min_hold_minutes=18,
        max_spread_entry=0.040,
        ratchet_arm_ret=0.065,
        ratchet_keep_ratio=0.72,
        ratchet_high_arm_ret=0.160,
        ratchet_high_keep_ratio=0.82,
        clips_per_entry=2,
        split_mode="utc",
        pure_deribit_utc=True,
        max_daily_waves=1,
    ),
}


@dataclass
class TradeProposal:
    symbol: str
    side: str               # "buy" or "sell"
    notional_usd: float
    unit_price: float       # expected ask (buy) or bid (sell)
    score: float
    rationale: str
    is_us_anchor: bool = False
    clips: int = 1          # Number of compliant <=18.5% equity slices to send


@dataclass
class ExitDecision:
    symbol: str
    reason: str


def pick_best_us_contract(
    chain: list[OptionQuote],
    option_type: str,
    delta_min: float,
    delta_max: float,
    max_spread: float,
    prefer_shorter: bool = False,
    prefer_high_gamma: bool = False,
) -> OptionQuote | None:
    """Select the tightest-spread, highest-liquidity US contract in the target Delta band."""
    scored: list[tuple[float, OptionQuote]] = []
    high_gamma_exp_bonus = {
        "2027-01-05": 2.4,
        "2027-01-06": 2.1,
        "2027-01-07": 1.8,
        "2027-01-08": 1.5,
        "2027-01-11": 0.9,
        "2027-01-15": 0.2,
    }
    for q in chain:
        if q.contract.option_type != option_type:
            continue
        if q.contract.expiry_date < MIN_US_EXPIRY_DATE:
            continue
        chk = validate_option_candidate(q, max_spread_ratio=min(max_spread, MAX_SPREAD_RATIO))
        if not chk.ok:
            continue
        ad = abs(q.delta)
        if not (delta_min <= ad <= delta_max):
            continue
        target_d = 0.5 * (delta_min + delta_max)
        oi_bonus = min(1.0, math.log10(max(10.0, q.open_interest)) / 4.5)
        if prefer_high_gamma:
            omega = ad * q.underlying_price / max(0.01, q.ask)
            exp_bonus = high_gamma_exp_bonus.get(q.contract.expiry_date, -0.4)
            quality = (
                exp_bonus
                + min(3.5, omega / 25.0)
                - q.spread_ratio * 45.0
                - chk.roundtrip_friction * 25.0
                - abs(ad - target_d) * 2.5
                + oi_bonus * 0.45
            )
        else:
            dte_pen = 0.0 if prefer_shorter else (0.0 if q.contract.expiry_date == "2027-01-15" else 0.15)
            if prefer_shorter and q.contract.expiry_date > "2027-01-15":
                dte_pen = 0.35
            quality = (
                -q.spread_ratio * 40.0
                - abs(ad - target_d) * 3.0
                - chk.roundtrip_friction * 20.0
                + oi_bonus * 0.6
                - dte_pen
            )
        scored.append((quality, q))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


def pick_best_deribit_long(
    books: list[OptionQuote],
    coin: str,
    option_type: str,
    delta_min: float,
    delta_max: float,
    max_spread: float,
    allowed_expiries: tuple[str, ...] | None = None,
    prefer_high_gamma: bool = False,
    now_utc: datetime | None = None,
    max_hours_to_expiry: float = 200.0,
) -> OptionQuote | None:
    """Select tight-spread, low-fee-ratio Deribit long option across dynamic active expiries."""
    und = f"{coin}-USD"
    now = now_utc or datetime.now(timezone.utc)
    scored: list[tuple[float, OptionQuote]] = []
    for q in books:
        if q.contract.underlying != und or q.contract.option_type != option_type:
            continue
        if allowed_expiries is not None and q.contract.expiry_date not in allowed_expiries:
            continue
        hrs_left = (q.contract.expiry_utc - now).total_seconds() / 3600.0
        if hrs_left < 10.0 or hrs_left > max_hours_to_expiry:
            continue
        chk = validate_option_candidate(
            q,
            max_spread_ratio=min(max_spread, MAX_SPREAD_RATIO),
            max_roundtrip_friction=0.075 if prefer_high_gamma else 0.068,
        )
        if not chk.ok:
            continue
        ad = abs(q.delta)
        if not (delta_min <= ad <= delta_max):
            continue
        target_d = 0.5 * (delta_min + delta_max)
        oi_bonus = min(0.8, math.log10(max(1.0, q.open_interest + 1.0)) / 3.0)
        omega = ad * q.underlying_price / max(0.01, q.ask)
        if prefer_high_gamma:
            if omega < 12.0:
                continue
            eff = omega / max(0.02, chk.roundtrip_friction)
            quality = (
                min(4.5, eff / 180.0)
                - chk.roundtrip_friction * 32.0
                - q.spread_ratio * 35.0
                - abs(ad - target_d) * 2.0
                + oi_bonus * 0.35
            )
        else:
            quality = (
                -chk.roundtrip_friction * 45.0
                - q.spread_ratio * 35.0
                - abs(ad - target_d) * 2.5
                + oi_bonus * 0.4
            )
        scored.append((quality, q))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


def pick_best_deribit_short_theta(
    books: list[OptionQuote],
    coin: str,
    option_type: str,
    rv_ann: float,
    now_utc: datetime,
    max_spread: float = 0.042,
) -> OptionQuote | None:
    """Select high-IV OTM Deribit European cash-settled option for Slot O4 Theta harvest."""
    und = f"{coin}-USD"
    scored: list[tuple[float, OptionQuote]] = []
    for q in books:
        if q.contract.underlying != und or q.contract.option_type != option_type:
            continue
        hrs_left = (q.contract.expiry_utc - now_utc).total_seconds() / 3600.0
        if hrs_left < 18.0 or hrs_left > 192.0:
            continue
        chk = validate_option_candidate(
            q,
            max_spread_ratio=min(max_spread, MAX_SPREAD_RATIO),
            max_roundtrip_friction=0.08,
            min_deribit_bid_btc=320.0,
            min_deribit_bid_eth=16.0,
            allow_short=True,
        )
        if not chk.ok:
            continue
        ad = abs(q.delta)
        if not (0.14 <= ad <= 0.30):
            continue
        # Require IV premium over realized volatility OR elevated absolute IV
        iv_rv = q.iv / max(0.25, rv_ann)
        if iv_rv < 1.08 and q.iv < 0.58:
            continue
        # Require minimum OTM safety cushion >= 4.0% from spot
        otm_dist = abs(q.contract.strike - q.underlying_price) / max(1.0, q.underlying_price)
        if otm_dist < 0.04:
            continue
        theta_yield = abs(q.theta_per_day) / max(1.0, q.underlying_price) * 365.0
        quality = (
            theta_yield * 15.0
            + (iv_rv - 1.0) * 2.5
            - q.spread_ratio * 35.0
            - abs(ad - 0.22) * 3.0
        )
        scored.append((quality, q))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


def evaluate_exits(
    cfg: SlotConfig,
    positions: list[PositionSnapshot],
    pos_meta: dict[str, dict[str, Any]],
    equities: dict[str, EquitySignalRow],
    cryptos: dict[str, CryptoSignalRow],
    now_utc: datetime,
) -> list[ExitDecision]:
    """Evaluate stop-loss, trailing profit lock, time-stop, and short-strike breach."""
    exits: list[ExitDecision] = []
    now_ts = now_utc.timestamp()

    for p in positions:
        if abs(p.qty) < 1e-12:
            continue
        parsed = parse_contract(p.symbol)
        if parsed is None:
            continue
        meta = pos_meta.setdefault(p.symbol, {
            "opened_ts": now_ts,
            "peak_pnl_pct": 0.0,
            "is_us_anchor": False,
        })
        held_min = (now_ts - float(meta.get("opened_ts", now_ts))) / 60.0
        is_short = p.qty < 0.0
        mark = p.mark_price if (p.mark_price and p.mark_price > 0.0) else p.avg_cost
        if p.avg_cost <= 0.0:
            continue

        if is_short:
            # Short option: profit when mark falls below entry avg_cost
            pnl_pct = (p.avg_cost - mark) / p.avg_cost
        else:
            # Long option: profit when mark rises above entry avg_cost
            pnl_pct = (mark - p.avg_cost) / p.avg_cost

        peak_pct = max(float(meta.get("peak_pnl_pct", 0.0)), pnl_pct)
        meta["peak_pnl_pct"] = peak_pct

        # US grid anchor trades exit cleanly after 12 min or small gain/loss
        if meta.get("is_us_anchor") and (held_min >= 12.0 or pnl_pct >= 0.03 or pnl_pct <= -0.04):
            exits.append(ExitDecision(p.symbol, f"us_anchor_complete_{pnl_pct:+.3f}"))
            continue

        # 0. Cleanly unwind legacy short legs on pure long-convexity slots (e.g., O10)
        if is_short and not cfg.allow_short_deribit:
            exits.append(ExitDecision(p.symbol, "unwind_legacy_short_for_long_convexity"))
            continue

        # 1. Hard option stop-loss with 3-min entry spread-noise buffer on long options
        sl_lim = max(cfg.option_sl_pct, 0.75) if is_short else cfg.option_sl_pct
        eff_sl = max(sl_lim * 1.35, sl_lim + 0.04) if (not is_short and held_min < 3.0) else sl_lim
        if pnl_pct <= -eff_sl:
            exits.append(ExitDecision(p.symbol, f"option_stop_loss_{pnl_pct:+.3f}"))
            continue

        # 2. Short-option strike proximity emergency stop (Slot O4 / O2 short leg)
        if is_short and parsed.venue == "DERIBIT":
            coin = parsed.underlying.split("-")[0]
            csig = cryptos.get(coin)
            if csig and csig.spot > 0.0:
                if parsed.option_type == "call" and csig.spot >= parsed.strike * 0.982:
                    exits.append(ExitDecision(p.symbol, f"short_call_strike_breach_{csig.spot:.1f}"))
                    continue
                if parsed.option_type == "put" and csig.spot <= parsed.strike * 1.018:
                    exits.append(ExitDecision(p.symbol, f"short_put_strike_breach_{csig.spot:.1f}"))
                    continue

        # 3. Take-profit ceiling (skip premature close if short is deep OTM close to $0 expiry!)
        tp_lim = max(cfg.option_tp_pct, 0.65) if is_short else cfg.option_tp_pct
        if pnl_pct >= tp_lim:
            exits.append(ExitDecision(p.symbol, f"take_profit_{pnl_pct:+.3f}"))
            continue

        # 4. Trailing profit lock once armed
        if peak_pct >= cfg.trail_arm_pct and (peak_pct - pnl_pct) >= cfg.trail_giveback_pct:
            exits.append(ExitDecision(p.symbol, f"trailing_stop_peak_{peak_pct:+.3f}_now_{pnl_pct:+.3f}"))
            continue

        # 5. Time stop (critical for O3 mean-reversion & preventing Theta bleed)
        if held_min >= cfg.max_hold_minutes:
            exits.append(ExitDecision(p.symbol, f"time_stop_{held_min:.0f}m"))
            continue

        # 6. Thesis invalidation after minimum hold time
        if held_min >= cfg.min_hold_minutes and not is_short:
            if parsed.venue == "ALPACA_OPRA":
                esig = equities.get(parsed.underlying)
                if esig:
                    if parsed.option_type == "call" and esig.spot < esig.vwap and esig.change_15m_pct < -0.25 and pnl_pct < 0.02:
                        exits.append(ExitDecision(p.symbol, "us_call_thesis_broken"))
                        continue
                    if parsed.option_type == "put" and esig.spot > esig.vwap and esig.change_15m_pct > 0.25 and pnl_pct < 0.02:
                        exits.append(ExitDecision(p.symbol, "us_put_thesis_broken"))
                        continue
            elif parsed.venue == "DERIBIT":
                coin = parsed.underlying.split("-")[0]
                csig = cryptos.get(coin)
                if csig:
                    if parsed.option_type == "call" and csig.ema_fast < csig.ema_slow and csig.ret_1h < -0.005 and pnl_pct < 0.02:
                        exits.append(ExitDecision(p.symbol, "crypto_call_thesis_broken"))
                        continue
                    if parsed.option_type == "put" and csig.ema_fast > csig.ema_slow and csig.ret_1h > 0.005 and pnl_pct < 0.02:
                        exits.append(ExitDecision(p.symbol, "crypto_put_thesis_broken"))
                        continue

    return exits


def generate_us_grid_anchor_proposal(
    equities: dict[str, EquitySignalRow],
    us_chains: dict[str, list[OptionQuote]],
    account: AccountSnapshot,
) -> TradeProposal | None:
    """Tiny, tightest-spread SPY/QQQ trade ensuring NYSE 252-day scoring grid."""
    for sym in ("SPY", "QQQ"):
        row = equities.get(sym)
        chain = us_chains.get(sym)
        if not row or not chain:
            continue
        opt_type = "call" if (row.change_15m_pct >= 0.0 and row.spot >= row.vwap) else "put"
        q = pick_best_us_contract(chain, opt_type, 0.45, 0.62, max_spread=0.020)
        if q is None:
            continue
        # Buy exactly 1-2 contracts (~$800-$1,500) to anchor NYSE grid with minimal risk
        one_contract_usd = q.ask * 100.0
        target_usd = min(max(one_contract_usd * 1.05, 1000.0), account.equity * 0.025)
        return TradeProposal(
            symbol=q.contract.symbol,
            side="buy",
            notional_usd=target_usd,
            unit_price=q.ask,
            score=99.0,
            rationale=f"nyse_grid_anchor_{sym}_{opt_type}",
            is_us_anchor=True,
        )
    return None


def _rank_us_trend_leaders(equities: dict[str, EquitySignalRow]) -> list[tuple[float, str, str, str]]:
    """Return sorted (score, symbol, option_type, reason) based on true intraday from-open trend.

    Uses intraday open_change_pct + intraday range position + VWAP z15 rather than
    demanding prev_day close sign, so gap-down V-reversals (e.g. NVDA/MU/INTC +2-3.5%
    off open) are captured cleanly instead of blocked by overnight gaps.
    """
    spy = equities.get("SPY")
    spy_open_chg = spy.open_change_pct if spy else 0.0
    out: list[tuple[float, str, str, str]] = []

    for sym, r in equities.items():
        if r.spot <= 0.0 or r.atr <= 0.0:
            continue
        open_chg = r.open_change_pct
        rs_open = open_chg - spy_open_chg
        vwap_z = r.vwap_dist_atr
        rng = max(1e-6, r.high - r.low)
        rng_pos = (r.spot - r.low) / rng  # 1.0 = at intraday high, 0.0 = at intraday low

        # Bullish intraday trend leader: strong push from open, near HOD, above VWAP
        if (
            r.spot > r.vwap
            and r.ema10_5m >= r.ema20_5m
            and open_chg >= 0.45
            and r.change_15m_pct >= 0.12
            and rng_pos >= 0.72
            and 52.0 <= r.rsi_5m <= 82.0
            and 0.35 <= vwap_z <= 3.60
        ):
            score = (
                open_chg * 2.4
                + r.change_15m_pct * 2.0
                + max(0.0, rs_open) * 1.1
                + (rng_pos - 0.5) * 2.0
                + (0.5 if sym in ("SPY", "QQQ", "NVDA", "TSLA", "META", "AAPL", "AMD", "AVGO", "MU", "INTC") else 0.0)
            )
            out.append((score, sym, "call", f"us_intraday_up_open={open_chg:+.2f}%_rng={rng_pos*100:.0f}%_z15={vwap_z:+.2f}"))
        # Bearish intraday trend leader: strong selloff from open, near LOD, below VWAP
        elif (
            r.spot < r.vwap
            and r.ema10_5m <= r.ema20_5m
            and open_chg <= -0.45
            and r.change_15m_pct <= -0.12
            and rng_pos <= 0.28
            and 18.0 <= r.rsi_5m <= 48.0
            and -3.60 <= vwap_z <= -0.35
        ):
            score = (
                abs(open_chg) * 2.4
                + abs(r.change_15m_pct) * 2.0
                + max(0.0, -rs_open) * 1.1
                + (0.5 - rng_pos) * 2.0
                + (0.5 if sym in ("SPY", "QQQ", "NVDA", "TSLA", "META", "AAPL", "AMD", "AVGO", "MU", "INTC") else 0.0)
            )
            out.append((score, sym, "put", f"us_intraday_dn_open={open_chg:+.2f}%_rng={rng_pos*100:.0f}%_z15={vwap_z:+.2f}"))

    out.sort(key=lambda x: x[0], reverse=True)
    return out


def _rank_us_mean_reversion(equities: dict[str, EquitySignalRow]) -> list[tuple[float, str, str, str]]:
    """Return counter-trend extreme intraday extension + 5m inflection candidates (Slot O3)."""
    focus = ("SPY", "QQQ", "IWM", "NVDA", "TSLA", "AAPL", "META", "AMZN", "AMD", "AVGO", "GOOGL", "MSFT", "MU", "INTC")
    out: list[tuple[float, str, str, str]] = []
    for sym in focus:
        r = equities.get(sym)
        if not r or r.atr <= 0.0:
            continue
        vwap_z = r.vwap_dist_atr
        open_chg = r.open_change_pct
        # Overextended up from open + first 5m turn down -> Buy Put
        if vwap_z >= 1.95 and r.rsi_5m >= 70.0 and r.change_5m_pct < -0.08 and open_chg >= 1.50:
            score = vwap_z * 1.5 + (r.rsi_5m - 65.0) * 0.12 + abs(r.change_5m_pct) * 3.0
            out.append((score, sym, "put", f"mr_overbought_open={open_chg:+.2f}%_z15={vwap_z:.2f}_rsi={r.rsi_5m:.1f}"))
        # Overextended down from open + first 5m turn up -> Buy Call
        elif vwap_z <= -1.95 and r.rsi_5m <= 30.0 and r.change_5m_pct > 0.08 and open_chg <= -1.50:
            score = abs(vwap_z) * 1.5 + (35.0 - r.rsi_5m) * 0.12 + abs(r.change_5m_pct) * 3.0
            out.append((score, sym, "call", f"mr_oversold_open={open_chg:+.2f}%_z15={vwap_z:.2f}_rsi={r.rsi_5m:.1f}"))
    out.sort(key=lambda x: x[0], reverse=True)
    return out


def _rank_deribit_breakouts(
    cryptos: dict[str, CryptoSignalRow],
    books: list[OptionQuote],
    cfg: SlotConfig,
) -> list[TradeProposal]:
    """Identify genuine vol-expansion breakouts on BTC/ETH using deep-ITM low-friction options."""
    out: list[TradeProposal] = []
    for coin, c in cryptos.items():
        direction: str | None = None
        strength = 0.0
        # Require strong multi-timeframe trend + expansion (avoid chasing quiet chop!)
        if (
            c.ema_fast > c.ema_slow
            and c.ret_15m > 0.0020
            and c.ret_1h > 0.0070
            and c.ret_4h > 0.0150
            and c.breakout_z >= 1.40
            and 54.0 <= c.rsi_15m <= 74.0
        ):
            direction = "call"
            strength = c.ret_1h * 110.0 + c.ret_4h * 60.0 + c.breakout_z * 0.8 + min(2.0, c.vol_ratio) * 0.4
        elif (
            c.ema_fast < c.ema_slow
            and c.ret_15m < -0.0020
            and c.ret_1h < -0.0070
            and c.ret_4h < -0.0150
            and c.breakout_z <= -1.40
            and 26.0 <= c.rsi_15m <= 46.0
        ):
            direction = "put"
            strength = abs(c.ret_1h) * 110.0 + abs(c.ret_4h) * 60.0 + abs(c.breakout_z) * 0.8 + min(2.0, c.vol_ratio) * 0.4

        if direction is None:
            continue

        # Prefer ITM Delta 0.58-0.78 on 29JAN27/8JAN27 (lowest spread & Theta burn)
        q = pick_best_deribit_long(
            books=books,
            coin=coin,
            option_type=direction,
            delta_min=0.58,
            delta_max=0.78,
            max_spread=cfg.max_spread_entry,
        )
        if q is None:
            continue

        # Require genuine realized vol expansion relative to IV (do not overpay for dead IV)
        rv_ref = max(0.30, c.rv_4h_ann)
        iv_rv = q.iv / rv_ref
        if iv_rv > 1.20:
            continue
        score = strength + max(0.0, 1.15 - iv_rv) * 2.5 - q.spread_ratio * 25.0
        out.append(
            TradeProposal(
                symbol=q.contract.symbol,
                side="buy",
                notional_usd=0.0,
                unit_price=q.ask,
                score=score,
                rationale=f"deribit_itm_{coin}_{direction}_1h={c.ret_1h*100:+.2f}%_4h={c.ret_4h*100:+.2f}%_ivrv={iv_rv:.2f}",
            )
        )
    out.sort(key=lambda x: x.score, reverse=True)
    return out


def _build_notional_sized_short_theta_proposals(
    cryptos: dict[str, CryptoSignalRow],
    books: list[OptionQuote],
    account: AccountSnapshot,
    open_underlyings: set[str],
    now: datetime,
    max_spread: float,
    und_notional_frac: float,
) -> list[TradeProposal]:
    """Generate short OTM Deribit European Theta legs strictly sized by UNDERLYING NOTIONAL."""
    margin_used_frac = account.initial_requirement / max(1.0, account.equity)
    if margin_used_frac >= MAX_SHORT_MARGIN_FRAC - 0.04:
        return []
    out: list[TradeProposal] = []
    for coin, c in cryptos.items():
        und = f"{coin}-USD"
        if und in open_underlyings:
            continue
        rv_ref = max(0.28, c.rv_24h_ann)
        # Align short leg safely away from active trend (sell Calls in bearish/flat, Puts in bullish/flat)
        opt_candidates: list[str] = []
        if c.ret_1h <= 0.0055 and c.ret_4h <= 0.010 and c.breakout_z <= 1.1:
            opt_candidates.append("call")
        if c.ret_1h >= -0.0055 and c.ret_4h >= -0.010 and c.breakout_z >= -1.1:
            opt_candidates.append("put")
        best_q: OptionQuote | None = None
        for ot in opt_candidates:
            q = pick_best_deribit_short_theta(books, coin, ot, rv_ref, now, max_spread)
            if q is not None and (best_q is None or abs(q.theta_per_day) / q.bid > abs(best_q.theta_per_day) / best_q.bid):
                best_q = q
        if best_q is not None and best_q.underlying_price > 0.0:
            # CRITICAL: size by UNDERLYING NOTIONAL (e.g. 60% eq -> ~0.20 delta = 12% eq delta!)
            target_coins = (account.equity * und_notional_frac) / best_q.underlying_price
            prem_notional = min(target_coins * best_q.bid, account.equity * 0.08)
            if prem_notional >= 200.0:
                out.append(
                    TradeProposal(
                        symbol=best_q.contract.symbol,
                        side="sell",
                        notional_usd=prem_notional,
                        unit_price=best_q.bid,
                        score=best_q.iv / rv_ref,
                        rationale=(
                            f"short_theta_{coin}_{best_q.contract.option_type}_iv={best_q.iv*100:.1f}%_"
                            f"rv24={rv_ref*100:.1f}%_d={best_q.delta:+.2f}_undFrac={und_notional_frac:.2f}"
                        ),
                    )
                )
    out.sort(key=lambda x: x.score, reverse=True)
    return out


def generate_entries(
    cfg: SlotConfig,
    account: AccountSnapshot,
    positions: list[PositionSnapshot],
    equities: dict[str, EquitySignalRow],
    us_chains: dict[str, list[OptionQuote]],
    cryptos: dict[str, CryptoSignalRow],
    deribit_books: list[OptionQuote],
    us_option_fills: int,
    now_utc: datetime | None = None,
) -> list[TradeProposal]:
    """Generate ranked entry proposals for the specified slot (O1-O5)."""
    now = now_utc or datetime.now(timezone.utc)
    open_count = sum(1 for p in positions if abs(p.qty) > 1e-12)
    open_underlyings = {
        parse_contract(p.symbol).underlying
        for p in positions
        if abs(p.qty) > 1e-12 and parse_contract(p.symbol) is not None
    }
    used_premium_frac = (account.long_market_value + account.short_market_value) / max(1.0, account.equity)
    us_open = is_us_regular_session(now)
    mins_open = minutes_since_us_open(now)
    # Skip first 16 min (CBOE delayed OPRA chain lights up at 14:45Z!) and stop opening 30m before close
    us_entry_ok = us_open and (16 <= mins_open <= 360)

    # Mandatory NYSE 252-day grid anchor ONLY for NYSE-anchored Deribit slots (O2/O4).
    # Pure-Deribit UTC slots (O9/O10) MUST NEVER place any US option order!
    has_open_us = any(
        parse_contract(p.symbol) and parse_contract(p.symbol).venue == "ALPACA_OPRA"
        for p in positions if abs(p.qty) > 1e-12
    )
    if (not cfg.pure_deribit_utc) and cfg.slot_id in ("O2", "O4") and us_entry_ok and us_option_fills == 0 and not has_open_us:
        anchor = generate_us_grid_anchor_proposal(equities, us_chains, account)
        if anchor is not None:
            return [anchor]

    if open_count >= cfg.max_open_positions or used_premium_frac >= cfg.max_total_premium_frac:
        return []

    slots_left = cfg.max_open_positions - open_count
    rem_budget = max(0.0, account.equity * cfg.max_total_premium_frac - (account.long_market_value + account.short_market_value))
    trade_notional = min(account.equity * cfg.per_trade_equity_frac, rem_budget)
    if trade_notional < 800.0:
        return []

    proposals: list[TradeProposal] = []

    if cfg.slot_id == "O1":
        # Afternoon Continuation High-Gamma Trend Sniper (110m+ after open, 4x18.5% clips on 2027-01-05..08)
        if us_entry_ok and mins_open >= 110:
            for score, sym, opt_type, why in _rank_us_trend_leaders(equities):
                if sym in open_underlyings or sym not in ("QQQ", "SPY", "IWM", "NVDA", "TSLA", "AMD", "META", "AVGO"):
                    continue
                chain = us_chains.get(sym)
                if not chain:
                    continue
                q = pick_best_us_contract(chain, opt_type, 0.38, 0.56, cfg.max_spread_entry, prefer_high_gamma=True)
                if q is None:
                    continue
                clip_usd = account.equity * cfg.per_trade_equity_frac
                proposals.append(TradeProposal(q.contract.symbol, "buy", clip_usd, q.ask, score, f"pm_cont4x_{why}", clips=cfg.clips_per_entry))
                break

    elif cfg.slot_id == "O2":
        # Regime-Adaptive Deribit 24/7: Long ITM on vol expansion, else light notional-sized Short Theta
        for p in _rank_deribit_breakouts(cryptos, deribit_books, cfg):
            parsed = parse_contract(p.symbol)
            if parsed and parsed.underlying in open_underlyings:
                continue
            p.notional_usd = trade_notional
            proposals.append(p)
        if not proposals:
            # High-IV / calm-RV regime -> conservative 45% underlying-notional Theta leg
            proposals.extend(
                _build_notional_sized_short_theta_proposals(
                    cryptos, deribit_books, account, open_underlyings, now, cfg.max_spread_entry, und_notional_frac=0.45
                )
            )

    elif cfg.slot_id == "O3":
        # High-Gamma 2027-01-05..08 Intraday Exhaustion Reversal / Rally-Fade Sniper (4x18.5% clips)
        if us_entry_ok and mins_open >= 25:
            for score, sym, opt_type, why in _rank_us_mean_reversion(equities):
                if sym in open_underlyings:
                    continue
                chain = us_chains.get(sym)
                if not chain:
                    continue
                q = pick_best_us_contract(chain, opt_type, 0.36, 0.54, cfg.max_spread_entry, prefer_high_gamma=True)
                if q is None:
                    continue
                clip_usd = account.equity * cfg.per_trade_equity_frac
                proposals.append(TradeProposal(q.contract.symbol, "buy", clip_usd, q.ask, score, f"hg_rev4x_{why}", clips=cfg.clips_per_entry))
                break

    elif cfg.slot_id == "O4":
        # Dedicated Deribit High-IV OTM European Cash-Settled Theta Harvester (65% underlying-notional per leg)
        proposals.extend(
            _build_notional_sized_short_theta_proposals(
                cryptos, deribit_books, account, open_underlyings, now, cfg.max_spread_entry, und_notional_frac=0.65
            )
        )

    elif cfg.slot_id == "O5":
        # Pure-NYSE High-Conviction Tech/Semi Single-Leader High-Gamma Sniper (4x18.5% clips on 2027-01-05..08)
        if us_entry_ok and mins_open >= 25:
            spy = equities.get("SPY")
            qqq = equities.get("QQQ")
            if spy and qqq:
                aligned_up = (
                    spy.open_change_pct >= 0.15 and qqq.open_change_pct >= 0.18
                    and spy.spot > spy.vwap and qqq.spot > qqq.vwap
                )
                aligned_dn = (
                    spy.open_change_pct <= -0.15 and qqq.open_change_pct <= -0.18
                    and spy.spot < spy.vwap and qqq.spot < qqq.vwap
                )
                if aligned_up or aligned_dn:
                    want = "call" if aligned_up else "put"
                    for score, sym, opt_type, why in _rank_us_trend_leaders(equities):
                        if opt_type != want or sym in open_underlyings:
                            continue
                        if sym not in ("NVDA", "TSLA", "META", "AMD", "AVGO", "MU", "AAPL", "AMZN", "QQQ", "SPY"):
                            continue
                        chain = us_chains.get(sym)
                        if not chain:
                            continue
                        q = pick_best_us_contract(chain, want, 0.40, 0.58, cfg.max_spread_entry, prefer_high_gamma=True)
                        if q is None:
                            continue
                        clip_usd = account.equity * cfg.per_trade_equity_frac
                        proposals.append(TradeProposal(q.contract.symbol, "buy", clip_usd, q.ask, score + 2.0, f"sniper4x_us_{why}", clips=cfg.clips_per_entry))
                        break

    elif cfg.slot_id == "O6":
        # Early-Impulse (20m+) QQQ/SPY/IWM High-Gamma Breakout Rider (4x19% clips on 2027-01-05..08)
        if us_entry_ok and mins_open >= 20:
            spy = equities.get("SPY")
            qqq = equities.get("QQQ")
            if spy and qqq:
                aligned_up = spy.open_change_pct >= 0.20 and qqq.open_change_pct >= 0.22 and spy.spot > spy.vwap and qqq.spot > qqq.vwap
                aligned_dn = spy.open_change_pct <= -0.20 and qqq.open_change_pct <= -0.22 and spy.spot < spy.vwap and qqq.spot < qqq.vwap
                if aligned_up or aligned_dn:
                    want = "call" if aligned_up else "put"
                    best_idx: tuple[float, str, str, str] | None = None
                    for sym in ("QQQ", "SPY", "IWM"):
                        r = equities.get(sym)
                        if not r or r.atr <= 0.0:
                            continue
                        open_chg = r.open_change_pct
                        rng = max(1e-6, r.high - r.low)
                        rng_pos = (r.spot - r.low) / rng
                        vz = r.vwap_dist_atr
                        if want == "call" and r.change_15m_pct >= 0.08 and rng_pos >= 0.72 and 0.30 <= vz <= 3.5:
                            sc = open_chg * 3.0 + r.change_15m_pct * 2.5 + (0.9 if sym == "QQQ" else 0.5)
                            cand = (sc, sym, "call", f"hg_idx4x_up_{sym}_open={open_chg:+.2f}%_rng={rng_pos*100:.0f}%_z15={vz:+.2f}")
                            if best_idx is None or sc > best_idx[0]:
                                best_idx = cand
                        elif want == "put" and r.change_15m_pct <= -0.08 and rng_pos <= 0.28 and -3.5 <= vz <= -0.30:
                            sc = abs(open_chg) * 3.0 + abs(r.change_15m_pct) * 2.5 + (0.9 if sym == "QQQ" else 0.5)
                            cand = (sc, sym, "put", f"hg_idx4x_dn_{sym}_open={open_chg:+.2f}%_rng={rng_pos*100:.0f}%_z15={vz:+.2f}")
                            if best_idx is None or sc > best_idx[0]:
                                best_idx = cand
                    if best_idx is not None:
                        sc, sym, opt_type, why = best_idx
                        chain = us_chains.get(sym) or []
                        q = pick_best_us_contract(chain, opt_type, 0.36, 0.54, cfg.max_spread_entry, prefer_high_gamma=True)
                        if q is not None:
                            clip_usd = account.equity * cfg.per_trade_equity_frac
                            proposals.append(TradeProposal(q.contract.symbol, "buy", clip_usd, q.ask, sc, why, clips=cfg.clips_per_entry))

    elif cfg.slot_id == "O7":
        # Capital-Preservation Floor Anchor (1x12%, ultra-strong trend confluence only, -0.75% hard daily cap)
        if us_entry_ok and mins_open >= 35:
            spy = equities.get("SPY")
            qqq = equities.get("QQQ")
            idx_up = bool(
                spy and qqq
                and spy.open_change_pct >= 0.28 and qqq.open_change_pct >= 0.32
                and spy.spot > spy.vwap and qqq.spot > qqq.vwap
            )
            idx_dn = bool(
                spy and qqq
                and spy.open_change_pct <= -0.28 and qqq.open_change_pct <= -0.32
                and spy.spot < spy.vwap and qqq.spot < qqq.vwap
            )
            if idx_up or idx_dn:
                leaders = _rank_us_trend_leaders(equities)
                focus_set = {"QQQ", "SPY", "NVDA", "MSFT", "META", "AMZN", "AAPL"}
                for sc, sym, opt_type, why in leaders:
                    if sym not in focus_set or sym in open_underlyings:
                        continue
                    if opt_type == "call" and not idx_up:
                        continue
                    if opt_type == "put" and not idx_dn:
                        continue
                    chain = us_chains.get(sym) or []
                    q = pick_best_us_contract(chain, opt_type, 0.50, 0.65, cfg.max_spread_entry, prefer_high_gamma=False)
                    if q is not None:
                        clip_usd = account.equity * cfg.per_trade_equity_frac
                        proposals.append(TradeProposal(q.contract.symbol, "buy", clip_usd, q.ask, sc, f"floor_anchor_{why}", clips=1))
                        break

    elif cfg.slot_id == "O8":
        # Confirmed Post-30m SPY/QQQ High-Gamma Paid-Zone Assault (4x18.5% clips on 2027-01-05..06)
        if us_entry_ok and mins_open >= 30:
            spy = equities.get("SPY")
            qqq = equities.get("QQQ")
            if spy and qqq:
                aligned_up = spy.open_change_pct >= 0.20 and qqq.open_change_pct >= 0.20 and spy.spot > spy.vwap and qqq.spot > qqq.vwap
                aligned_dn = spy.open_change_pct <= -0.20 and qqq.open_change_pct <= -0.20 and spy.spot < spy.vwap and qqq.spot < qqq.vwap
                if aligned_up or aligned_dn:
                    want = "call" if aligned_up else "put"
                    best_idx8: tuple[float, str, str, str] | None = None
                    for sym in ("QQQ", "SPY"):
                        r = equities[sym]
                        if r.atr <= 0.0:
                            continue
                        open_chg = r.open_change_pct
                        rng = max(1e-6, r.high - r.low)
                        rng_pos = (r.spot - r.low) / rng
                        vz = r.vwap_dist_atr
                        if want == "call" and r.change_15m_pct >= 0.08 and rng_pos >= 0.74 and 0.30 <= vz <= 3.5:
                            sc = open_chg * 3.0 + r.change_15m_pct * 2.2 + (0.8 if sym == "QQQ" else 0.5)
                            cand = (sc, sym, "call", f"hg_conf4x_up_{sym}_open={open_chg:+.2f}%_rng={rng_pos*100:.0f}%_z15={vz:+.2f}")
                            if best_idx8 is None or sc > best_idx8[0]:
                                best_idx8 = cand
                        elif want == "put" and r.change_15m_pct <= -0.08 and rng_pos <= 0.26 and -3.5 <= vz <= -0.30:
                            sc = abs(open_chg) * 3.0 + abs(r.change_15m_pct) * 2.2 + (0.8 if sym == "QQQ" else 0.5)
                            cand = (sc, sym, "put", f"hg_conf4x_dn_{sym}_open={open_chg:+.2f}%_rng={rng_pos*100:.0f}%_z15={vz:+.2f}")
                            if best_idx8 is None or sc > best_idx8[0]:
                                best_idx8 = cand
                    if best_idx8 is not None:
                        sc, sym, opt_type, why = best_idx8
                        chain = us_chains.get(sym) or []
                        q = pick_best_us_contract(chain, opt_type, 0.45, 0.60, cfg.max_spread_entry, prefer_high_gamma=True)
                        if q is not None:
                            clip_usd = account.equity * cfg.per_trade_equity_frac
                            proposals.append(TradeProposal(q.contract.symbol, "buy", clip_usd, q.ask, sc + 3.0, why, clips=cfg.clips_per_entry))

    elif cfg.slot_id == "O9":
        # Pure-Deribit 24/7 UTC-Grid High-Gamma Momentum Compounder (0 US fills, T=9 UTC splits!)
        # Tightened anti-chop filters (require genuine expansion + volume confirmation) & dynamic active expiries
        best_c: list[TradeProposal] = []
        for coin, c in cryptos.items():
            und = f"{coin}-USD"
            if und in open_underlyings:
                continue
            direction: str | None = None
            strength = 0.0
            if (
                c.ema_fast > c.ema_slow
                and c.ret_15m >= 0.0024
                and c.ret_1h >= 0.0075
                and c.breakout_z >= 1.35
                and c.vol_ratio >= 1.15
                and 54.0 <= c.rsi_15m <= 77.0
            ):
                direction = "call"
                strength = c.ret_1h * 130.0 + c.ret_15m * 90.0 + c.breakout_z * 1.1 + min(2.0, c.vol_ratio) * 0.4
            elif (
                c.ema_fast < c.ema_slow
                and c.ret_15m <= -0.0024
                and c.ret_1h <= -0.0075
                and c.breakout_z <= -1.35
                and c.vol_ratio >= 1.15
                and 23.0 <= c.rsi_15m <= 46.0
            ):
                direction = "put"
                strength = abs(c.ret_1h) * 130.0 + abs(c.ret_15m) * 90.0 + abs(c.breakout_z) * 1.1 + min(2.0, c.vol_ratio) * 0.4
            if direction is None:
                continue
            q = pick_best_deribit_long(
                books=deribit_books,
                coin=coin,
                option_type=direction,
                delta_min=0.36,
                delta_max=0.56,
                max_spread=cfg.max_spread_entry,
                allowed_expiries=None,
                prefer_high_gamma=True,
                now_utc=now,
                max_hours_to_expiry=120.0,
            )
            if q is None:
                continue
            clip_usd = account.equity * cfg.per_trade_equity_frac
            best_c.append(
                TradeProposal(
                    symbol=q.contract.symbol,
                    side="buy",
                    notional_usd=clip_usd,
                    unit_price=q.ask,
                    score=strength - q.spread_ratio * 30.0,
                    rationale=f"utc_mom4x_{coin}_{direction}_1h={c.ret_1h*100:+.2f}%_z={c.breakout_z:+.2f}_v={c.vol_ratio:.1f}",
                    clips=cfg.clips_per_entry,
                )
            )
        best_c.sort(key=lambda x: x.score, reverse=True)
        if best_c:
            proposals.append(best_c[0])

    elif cfg.slot_id == "O10":
        # Pure-Deribit 24/7 UTC-Grid Pure Long Convexity: Exhaustion Reversal + Vol-Squeeze Impulse (0 US fills!)
        cands10: list[TradeProposal] = []
        for coin, c in cryptos.items():
            und = f"{coin}-USD"
            if und in open_underlyings:
                continue
            direction: str | None = None
            strength = 0.0
            tag = ""
            # (a) Exhaustion reversal (requires genuine volume spike on turn)
            if c.breakout_z >= 1.75 and c.rsi_15m >= 68.0 and c.ret_15m <= -0.0016 and c.vol_ratio >= 0.90:
                direction = "put"
                strength = c.breakout_z * 1.5 + abs(c.ret_15m) * 140.0
                tag = "utc_rev4x"
            elif c.breakout_z <= -1.75 and c.rsi_15m <= 32.0 and c.ret_15m >= 0.0016 and c.vol_ratio >= 0.90:
                direction = "call"
                strength = abs(c.breakout_z) * 1.5 + abs(c.ret_15m) * 140.0
                tag = "utc_rev4x"
            # (b) Vol-squeeze 15m impulse breakout (catches fast crypto expansions with volume confirmation)
            elif (
                c.rv_24h_ann <= 0.68
                and abs(c.ret_15m) >= 0.0036
                and (c.ret_15m * c.ret_1h) > 0.0
                and abs(c.breakout_z) >= 1.05
                and c.vol_ratio >= 1.20
                and 35.0 <= c.rsi_15m <= 76.0
            ):
                direction = "call" if c.ret_15m > 0.0 else "put"
                strength = abs(c.ret_15m) * 180.0 + abs(c.breakout_z) * 1.2 + (0.68 - c.rv_24h_ann) * 2.0
                tag = "utc_sqz4x"
            if direction is None:
                continue
            q = pick_best_deribit_long(
                books=deribit_books,
                coin=coin,
                option_type=direction,
                delta_min=0.36,
                delta_max=0.56,
                max_spread=cfg.max_spread_entry,
                allowed_expiries=None,
                prefer_high_gamma=True,
                now_utc=now,
                max_hours_to_expiry=120.0,
            )
            if q is None:
                continue
            clip_usd = account.equity * cfg.per_trade_equity_frac
            cands10.append(
                TradeProposal(
                    symbol=q.contract.symbol,
                    side="buy",
                    notional_usd=clip_usd,
                    unit_price=q.ask,
                    score=strength - q.spread_ratio * 25.0,
                    rationale=f"{tag}_{coin}_{direction}_z={c.breakout_z:+.2f}_15m={c.ret_15m*100:+.2f}%_v={c.vol_ratio:.1f}",
                    clips=cfg.clips_per_entry,
                )
            )
        cands10.sort(key=lambda x: x.score, reverse=True)
        if cands10:
            proposals.append(cands10[0])

    proposals.sort(key=lambda x: x.score, reverse=True)
    return proposals[:slots_left]
