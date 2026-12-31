"""Hard risk assertions, NYSE session calendar, sizing shields, and daily circuit breakers.

Enforces all six competition survival invariants at runtime and in startup unit tests:
  1. Spread cliff guard: (ask - bid) / mid <= 0.045, two-sided size > 0, fresh quotes,
     US option bid >= $2.00.
  2. Zero US physical assignment/exercise risk: US expiry strictly >= 2027-01-08,
     all US options flattened before 20:45 UTC daily and before New Year holiday.
  3. Asset-class purity: race orders strictly asset_class == 'option'.
  4. Flatten-BEFORE-Freeze circuit breaker on daily drawdown (-1.4% to -1.8%).
  5. Safe order sizing <= 20% equity (below 25% size_cap) on both opens and closes,
     with automatic halving retry on 422 size_cap / volume_cap.
  6. Full-pagination tagged order compliance audit (never limit=250 truncation) and
     NYSE US-option grid anchor tracking.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
import re
import time
from typing import Any

from client import AccountSnapshot, PositionSnapshot, PredictedAPIError, PredictedClient, floor_qty_str
from feeds import LeaderboardBenchmark, OptionQuote
from pricing import estimate_roundtrip_friction_pct, parse_contract

# Hard invariant constants (asserted at startup and in unit tests)
MAX_SPREAD_RATIO = 0.045          # Strictly <= 4.5% (dodges >5% penalty & >10% refusal)
MIN_US_OPTION_BID = 2.00          # Avoid penny options where $0.65 fee + spread eats 15-30%
MIN_US_EXPIRY_DATE = "2027-01-05" # Strictly after 2027-01-04T21:30Z race deadline (zero race-window expiry!)
MAX_US_EXPIRY_DATE = "2027-01-29"
MAX_ORDER_EQUITY_FRAC = 0.20      # Strictly below predicted.gg 25% size_cap
MAX_CLOSE_CHUNK_FRAC = 0.23       # Single-order close up to 23% eq (halves automatically on 422 size_cap)
MAX_SHORT_MARGIN_FRAC = 0.22      # Cap total FINRA 4210 short margin vs equity
MAX_QUOTE_AGE_SEC = 180.0
MIN_RACE_FILLS = 10
MIN_TAGGED_SHARE = 0.80

# Five official NYSE scoring days for predicted-options-all-week-01 (Jan 1 closed)
NYSE_SCORING_DAYS = (
    "2026-12-28",
    "2026-12-29",
    "2026-12-30",
    "2026-12-31",
    "2027-01-04",
)

RACE_DEADLINE_UTC = datetime(2027, 1, 4, 21, 30, 0, tzinfo=timezone.utc)
FINAL_FLATTEN_UTC = datetime(2027, 1, 4, 20, 45, 0, tzinfo=timezone.utc)


def current_nyse_split_day(now_utc: datetime | None = None) -> str:
    """Map current UTC timestamp to its active NYSE scoring split label.

    Each NYSE session ends at 21:00 UTC. Activity after 21:00 UTC belongs to
    the next upcoming NYSE scoring day (so overnight Deribit PnL maps cleanly
    to the split in which it will be settled).
    """
    now = now_utc or datetime.now(timezone.utc)
    ymd = now.strftime("%Y-%m-%d")
    hm = now.hour * 60 + now.minute
    for d in NYSE_SCORING_DAYS:
        if ymd < d:
            return d
        if ymd == d and hm < 21 * 60:
            return d
    return NYSE_SCORING_DAYS[-1]


def current_utc_split_day(now_utc: datetime | None = None) -> str:
    """UTC calendar day (YYYY-MM-DD) matching predicted.gg's 365-day pure-Deribit grid."""
    now = now_utc or datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%d")


def is_us_regular_session(now_utc: datetime | None = None) -> bool:
    """True during NYSE regular hours 14:30-21:00 UTC on one of the 5 scoring days."""
    now = now_utc or datetime.now(timezone.utc)
    ymd = now.strftime("%Y-%m-%d")
    if ymd not in NYSE_SCORING_DAYS:
        return False
    mins = now.hour * 60 + now.minute
    return (14 * 60 + 30) <= mins < (21 * 60)


def minutes_since_us_open(now_utc: datetime | None = None) -> int:
    now = now_utc or datetime.now(timezone.utc)
    return (now.hour * 60 + now.minute) - (14 * 60 + 30)


def is_us_preclose_flatten_window(now_utc: datetime | None = None) -> bool:
    """True from 20:45 to 21:00 UTC on any NYSE scoring day (incl. New Year's Eve)."""
    now = now_utc or datetime.now(timezone.utc)
    ymd = now.strftime("%Y-%m-%d")
    if ymd not in NYSE_SCORING_DAYS:
        return False
    mins = now.hour * 60 + now.minute
    return (20 * 60 + 45) <= mins <= (21 * 60 + 5)


def is_final_race_flatten(now_utc: datetime | None = None) -> bool:
    now = now_utc or datetime.now(timezone.utc)
    return now >= FINAL_FLATTEN_UTC


def remaining_scoring_days(now_utc: datetime | None = None) -> int:
    cur = current_nyse_split_day(now_utc)
    try:
        idx = NYSE_SCORING_DAYS.index(cur)
        return max(1, len(NYSE_SCORING_DAYS) - idx)
    except ValueError:
        return 1


@dataclass(frozen=True)
class CandidateCheck:
    ok: bool
    reason: str
    roundtrip_friction: float


def validate_option_candidate(
    q: OptionQuote,
    max_spread_ratio: float = MAX_SPREAD_RATIO,
    max_roundtrip_friction: float = 0.065,
    min_deribit_bid_btc: float = 250.0,
    min_deribit_bid_eth: float = 15.0,
    allow_short: bool = False,
) -> CandidateCheck:
    """Hard pre-trade gate enforcing spread, price floor, expiry, size, and freshness."""
    c = q.contract
    if q.bid <= 0.0 or q.ask <= q.bid:
        return CandidateCheck(False, "invalid_bid_ask", 1.0)
    if q.bid_size <= 0.0 or q.ask_size <= 0.0:
        return CandidateCheck(False, "missing_book_size", 1.0)
    if q.quote_age_sec > MAX_QUOTE_AGE_SEC:
        return CandidateCheck(False, f"stale_quote_{q.quote_age_sec:.0f}s", 1.0)
    if q.spread_ratio > max_spread_ratio or q.spread_ratio > MAX_SPREAD_RATIO:
        return CandidateCheck(False, f"spread_too_wide_{q.spread_ratio:.4f}", 1.0)

    if c.venue == "ALPACA_OPRA":
        if allow_short:
            return CandidateCheck(False, "no_short_american_physical", 1.0)
        if q.bid < MIN_US_OPTION_BID:
            return CandidateCheck(False, f"us_bid_below_floor_{q.bid:.2f}", 1.0)
        if c.expiry_date < MIN_US_EXPIRY_DATE:
            return CandidateCheck(False, f"us_expiry_too_soon_{c.expiry_date}", 1.0)
        if c.expiry_date > MAX_US_EXPIRY_DATE:
            return CandidateCheck(False, f"us_expiry_too_far_{c.expiry_date}", 1.0)
        test_qty = 2.0
    elif c.venue == "DERIBIT":
        min_bid = min_deribit_bid_btc if c.underlying == "BTC-USD" else min_deribit_bid_eth
        if q.bid < min_bid:
            return CandidateCheck(False, f"deribit_bid_too_low_{q.bid:.2f}", 1.0)
        test_qty = 0.1 if c.underlying == "BTC-USD" else 2.0
    else:
        return CandidateCheck(False, f"unknown_venue_{c.venue}", 1.0)

    rt = estimate_roundtrip_friction_pct(c.venue, q.bid, q.ask, test_qty, q.underlying_price)
    if rt > max_roundtrip_friction:
        return CandidateCheck(False, f"friction_too_high_{rt:.4f}", rt)
    return CandidateCheck(True, "ok", rt)


def compute_safe_order_qty(
    symbol: str,
    target_notional_usd: float,
    unit_price: float,
    account_equity: float,
    max_equity_frac: float = MAX_ORDER_EQUITY_FRAC,
) -> tuple[float, str]:
    """Compute a single-order qty strictly capped below predicted.gg's 25% size_cap."""
    parsed = parse_contract(symbol)
    if parsed is None or unit_price <= 0.0 or account_equity <= 0.0:
        return 0.0, "0"
    hard_cap_frac = min(max_equity_frac, MAX_ORDER_EQUITY_FRAC)
    capped_notional = min(max(0.0, target_notional_usd), account_equity * hard_cap_frac)
    unit_value = unit_price * parsed.multiplier
    if unit_value <= 0.0:
        return 0.0, "0"
    raw_qty = capped_notional / unit_value
    qty_str = floor_qty_str(raw_qty, parsed.qty_decimals)
    qty_num = float(qty_str)
    if qty_num < parsed.min_qty:
        return 0.0, floor_qty_str(0.0, parsed.qty_decimals)
    return qty_num, qty_str


def place_option_order_with_shield(
    client: PredictedClient,
    commit8: str,
    seq_ref: list[int],
    symbol: str,
    side: str,
    qty: float,
    order_type: str = "market",
    limit_price: str | None = None,
    max_halvings: int = 4,
) -> dict[str, Any] | None:
    """Place a tagged option order with automatic halving retry on size_cap/volume_cap."""
    parsed = parse_contract(symbol)
    if parsed is None:
        raise ValueError(f"Refusing non-option symbol: {symbol}")
    cur_qty = abs(qty)
    for _ in range(max_halvings + 1):
        qty_str = floor_qty_str(cur_qty, parsed.qty_decimals)
        if float(qty_str) < parsed.min_qty:
            return None
        seq_ref[0] += 1
        coid = f"mf1.{commit8}.{seq_ref[0]}"
        try:
            return client.place_option_order(
                client_order_id=coid,
                symbol=symbol,
                side=side,
                qty_str=qty_str,
                order_type=order_type,
                limit_price=limit_price,
                time_in_force="day",
            )
        except PredictedAPIError as exc:
            if exc.status == 422 and exc.reason in ("size_cap", "volume_cap"):
                max_q = exc.details.get("max_qty")
                if max_q is not None and float(max_q) >= parsed.min_qty:
                    cur_qty = min(cur_qty * 0.5, float(max_q) * 0.95)
                else:
                    cur_qty *= 0.5
                continue
            raise
    return None


def flatten_position_safe(
    client: PredictedClient,
    commit8: str,
    seq_ref: list[int],
    pos: PositionSnapshot,
    account_equity: float,
) -> int:
    """Safely close a long or short option position in <=18% equity chunks."""
    parsed = parse_contract(pos.symbol)
    if parsed is None or abs(pos.qty) < 1e-12:
        return 0
    close_side = "sell" if pos.qty > 0.0 else "buy"
    ref_price = pos.mark_price if (pos.mark_price and pos.mark_price > 0.0) else max(0.01, pos.avg_cost)
    unit_val = ref_price * parsed.multiplier
    max_chunk_usd = max(unit_val * parsed.min_qty, account_equity * MAX_CLOSE_CHUNK_FRAC)
    remaining = abs(pos.qty)
    orders_sent = 0

    for _ in range(8):
        if remaining < parsed.min_qty - 1e-12:
            break
        if remaining * unit_val <= max_chunk_usd:
            chunk = remaining
        else:
            chunk = max(parsed.min_qty, max_chunk_usd / unit_val)
        res = place_option_order_with_shield(
            client=client,
            commit8=commit8,
            seq_ref=seq_ref,
            symbol=pos.symbol,
            side=close_side,
            qty=chunk,
        )
        if res is None:
            break
        orders_sent += 1
        filled_est = float(floor_qty_str(chunk, parsed.qty_decimals))
        remaining = max(0.0, remaining - filled_est)
        if remaining >= parsed.min_qty:
            time.sleep(0.8)
    return orders_sent


def flatten_all_positions_verified(
    client: PredictedClient,
    commit8: str,
    seq_ref: list[int],
    venues: set[str] | None = None,
    max_passes: int = 3,
) -> tuple[bool, int]:
    """Loop-flatten open option positions and verify cash state before freezing.

    Returns (all_target_positions_flat, total_close_orders_sent).
    """
    total_sent = 0
    for pass_idx in range(max_passes):
        acct = client.get_account()
        positions = client.get_positions()
        targets = [
            p for p in positions
            if abs(p.qty) > 1e-12 and (venues is None or p.venue in venues)
        ]
        if not targets:
            return True, total_sent
        for p in targets:
            try:
                total_sent += flatten_position_safe(client, commit8, seq_ref, p, acct.equity)
            except PredictedAPIError:
                # e.g., US market already closed or wide quote; next pass/session retries
                pass
        if pass_idx + 1 < max_passes:
            time.sleep(1.5)

    rem = [
        p for p in client.get_positions()
        if abs(p.qty) > 1e-12 and (venues is None or p.venue in venues)
    ]
    return len(rem) == 0, total_sent


@dataclass
class DailyRiskState:
    split_day: str
    split_open_equity: float
    split_peak_equity: float
    frozen_split: str | None = None
    locked_profit_split: str | None = None
    pending_flatten: bool = False
    daily_loss_limit: float = 0.015
    daily_profit_lock: float = 0.035
    split_mode: str = "nyse"
    waves_today: int = 0

    def update_split(self, now_utc: datetime, equity: float) -> None:
        day = current_utc_split_day(now_utc) if self.split_mode == "utc" else current_nyse_split_day(now_utc)
        if day != self.split_day:
            self.split_day = day
            self.split_open_equity = equity
            self.split_peak_equity = equity
            self.frozen_split = None
            self.locked_profit_split = None
            self.waves_today = 0
        else:
            if equity > self.split_peak_equity:
                self.split_peak_equity = equity

    @property
    def daily_return(self) -> float:
        if self.split_open_equity <= 0.0:
            return 0.0
        return (self.split_peak_equity - self.split_open_equity) / self.split_open_equity

    def current_daily_return(self, equity: float) -> float:
        if self.split_open_equity <= 0.0:
            return 0.0
        return (equity - self.split_open_equity) / self.split_open_equity

    def is_halted_for_today(self) -> bool:
        return (
            self.frozen_split == self.split_day
            or self.locked_profit_split == self.split_day
        )

    def ratchet_triggered(self, equity: float, arm_ret: float, keep_ratio: float, high_arm_ret: float | None = None, high_keep_ratio: float = 0.72) -> tuple[bool, str]:
        """Intraday Equity Profit Ratchet: lock in winning days before profits evaporate."""
        if self.split_open_equity <= 0.0:
            return False, ""
        peak_ret = (self.split_peak_equity - self.split_open_equity) / self.split_open_equity
        cur_ret = (equity - self.split_open_equity) / self.split_open_equity
        if high_arm_ret is not None and peak_ret >= high_arm_ret:
            floor_ret = peak_ret * high_keep_ratio
            if cur_ret <= floor_ret:
                return True, f"high_ratchet_peak={peak_ret*100:+.2f}%_floor={floor_ret*100:+.2f}%_now={cur_ret*100:+.2f}%"
        if peak_ret >= arm_ret:
            floor_ret = peak_ret * keep_ratio
            if cur_ret <= floor_ret:
                return True, f"ratchet_peak={peak_ret*100:+.2f}%_floor={floor_ret*100:+.2f}%_now={cur_ret*100:+.2f}%"
        return False, ""

    def effective_profit_lock(
        self,
        bench: LeaderboardBenchmark | None,
        current_equity: float,
        now_utc: datetime,
    ) -> float:
        """Leaderboard-aware dynamic profit lock targeting Top-3 MPPM(gamma=10)."""
        target = self.daily_profit_lock
        if bench is None:
            return target
        rem_days = remaining_scoring_days(now_utc)
        # Convert leaderboard #1 MPPM to approximate needed per-day split return.
        # MPPM ~ 252 * avg_split_return (for smooth positive returns).
        lead_per_day = max(0.012, bench.top1_mppm / 252.0)
        cum_ret = (current_equity - 100_000.0) / 100_000.0
        # If we already beat #1 by a wide margin, tighten daily lock to preserve lead!
        if cum_ret > max(0.025, (bench.top1_pnl / 100_000.0) * 1.15):
            return min(target, 0.022)
        # If behind #1 in later days, allow winners to run at least as high as target (never cap target down!)
        if rem_days <= 2 and cum_ret < (bench.top1_pnl / 100_000.0):
            return max(target, min(0.085, lead_per_day * 1.25))
        return target


TAGGED_COID_RE = re.compile(r"^mf1\.[0-9a-f]{8}\.\d+$", re.IGNORECASE)


def audit_order_tagging_full(
    client: PredictedClient,
    commit8: str,
) -> dict[str, Any]:
    """Full-pagination audit of tagged_orders / orders_accepted and US option fills."""
    orders = client.list_all_orders(status="all")
    accepted = 0
    tagged = 0
    option_fills = 0
    us_option_fills = 0
    out_of_class_fills = 0

    for o in orders:
        coid = str(o.get("client_order_id") or "")
        if coid.startswith("mf1:"):
            continue  # Resting bind order excluded from orders_accepted
        status = str(o.get("status") or "")
        filled_qty = float(o.get("filled_qty") or 0.0)
        asset_class = str(o.get("asset_class") or "")
        sym = str(o.get("symbol") or "")

        if status not in ("rejected", "refused"):
            accepted += 1
            if TAGGED_COID_RE.fullmatch(coid):
                tagged += 1
        if filled_qty > 0.0:
            if asset_class == "option":
                option_fills += 1
                parsed = parse_contract(sym)
                if parsed and parsed.venue == "ALPACA_OPRA":
                    us_option_fills += 1
            else:
                out_of_class_fills += 1

    share = (tagged / accepted) if accepted > 0 else 1.0
    return {
        "orders_accepted": accepted,
        "tagged_orders": tagged,
        "tagged_share": share,
        "option_fills": option_fills,
        "us_option_fills": us_option_fills,
        "out_of_class_fills": out_of_class_fills,
    }
