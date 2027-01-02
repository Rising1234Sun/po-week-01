"""Live autonomous options trading bot runner for Slots O1-O5.

Runs outside the sandbox using Python 3.13 stdlib only. Enforces startup
self-check assertions, persisted order sequence & daily risk state, live
leaderboard telemetry, Flatten-BEFORE-Freeze daily drawdown protection,
NYSE pre-close & final-deadline flattening, and full-pagination tagging audit.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from client import PredictedAPIError, PredictedClient
from feeds import (
    LeaderboardBenchmark,
    OptionQuote,
    fetch_cboe_us_chain,
    fetch_crypto_signals,
    fetch_deribit_ticker,
    fetch_deribit_usdc_books,
    fetch_leaderboard_benchmark,
    fetch_us_equity_scanner,
)
from pricing import parse_contract
from risk import (
    MAX_ORDER_EQUITY_FRAC,
    MAX_SPREAD_RATIO,
    MIN_RACE_FILLS,
    MIN_US_EXPIRY_DATE,
    MIN_US_OPTION_BID,
    DailyRiskState,
    audit_order_tagging_full,
    compute_safe_order_qty,
    current_nyse_split_day,
    current_utc_split_day,
    flatten_all_positions_verified,
    flatten_position_safe,
    is_final_race_flatten,
    is_us_preclose_flatten_window,
    is_us_regular_session,
    place_option_order_with_shield,
    validate_option_candidate,
)
from strategies import (
    SLOT_CONFIGS,
    SlotConfig,
    _rank_us_mean_reversion,
    _rank_us_trend_leaders,
    evaluate_exits,
    generate_entries,
)

COMMIT8_RE = re.compile(r"^[0-9a-f]{8}$", re.IGNORECASE)
_STOP_REQUESTED = False


def _handle_sigterm(signum: int, frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def verify_startup_invariants(cfg: SlotConfig) -> None:
    """Refuse startup if any hard competition survival invariant is misconfigured."""
    assert MAX_SPREAD_RATIO <= 0.045, "Spread cliff invariant violated"
    assert cfg.max_spread_entry <= MAX_SPREAD_RATIO, "Slot spread exceeds 4.5% hard cap"
    assert MIN_US_OPTION_BID >= 2.00, "US option minimum bid floor violated"
    assert MIN_US_EXPIRY_DATE >= "2027-01-05", "US expiry must be strictly past 2027-01-04 deadline"
    assert MAX_ORDER_EQUITY_FRAC <= 0.22, "Order equity cap must stay safely below 25% size_cap"
    assert cfg.per_trade_equity_frac <= MAX_ORDER_EQUITY_FRAC, "Slot trade size exceeds safe cap"
    assert 0.005 <= cfg.daily_loss_limit <= 0.050, "Daily loss limit out of safe MPPM(gamma=10) range"


class SlotRunner:
    def __init__(
        self,
        cfg: SlotConfig,
        client: PredictedClient,
        commit8: str,
        state_path: Path,
        poll_sec: int = 60,
        agent_handle: str = "",
    ):
        self.cfg = cfg
        self.client = client
        self.commit8 = commit8.lower()
        self.state_path = state_path
        self.poll_sec = poll_sec
        self.agent_handle = agent_handle.strip()

        self.seq_ref: list[int] = [int(time.time())]
        self.pos_meta: dict[str, dict[str, Any]] = {}
        self.risk = DailyRiskState(
            split_day=current_utc_split_day() if cfg.split_mode == "utc" else current_nyse_split_day(),
            split_open_equity=100_000.0,
            split_peak_equity=100_000.0,
            daily_loss_limit=cfg.daily_loss_limit,
            daily_profit_lock=cfg.daily_profit_lock,
            split_mode=cfg.split_mode,
        )
        self.tradable_deribit: set[str] = set()
        self.deribit_catalog_ts = 0.0
        self.bench: LeaderboardBenchmark | None = None
        self.bench_ts = 0.0
        self.audit_cache: dict[str, Any] = {
            "orders_accepted": 0,
            "tagged_orders": 0,
            "tagged_share": 1.0,
            "option_fills": 0,
            "us_option_fills": 0,
            "out_of_class_fills": 0,
        }
        self.audit_ts = 0.0
        self.us_chain_cache: dict[str, tuple[float, list[OptionQuote]]] = {}
        self._load_state()

    def _log(self, msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        print(f"[{ts}] [{self.cfg.slot_id}] {msg}", flush=True)

    def _load_state(self) -> None:
        if not self.state_path.is_file():
            return
        try:
            doc = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.seq_ref[0] = max(self.seq_ref[0], int(doc.get("seq", self.seq_ref[0])))
            self.pos_meta = dict(doc.get("pos_meta", {}))
            r = doc.get("risk", {})
            if r:
                self.risk.split_day = str(r.get("split_day", self.risk.split_day))
                self.risk.split_open_equity = float(r.get("split_open_equity", 100_000.0))
                self.risk.split_peak_equity = float(r.get("split_peak_equity", 100_000.0))
                self.risk.frozen_split = r.get("frozen_split")
                self.risk.locked_profit_split = r.get("locked_profit_split")
                self.risk.pending_flatten = bool(r.get("pending_flatten", False))
                self.risk.waves_today = int(r.get("waves_today", 0))
        except Exception as exc:
            self._log(f"WARN state load failed: {exc}")

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "slot": self.cfg.slot_id,
            "commit8": self.commit8,
            "seq": self.seq_ref[0],
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "pos_meta": self.pos_meta,
            "audit": self.audit_cache,
            "risk": {
                "split_day": self.risk.split_day,
                "split_open_equity": self.risk.split_open_equity,
                "split_peak_equity": self.risk.split_peak_equity,
                "frozen_split": self.risk.frozen_split,
                "locked_profit_split": self.risk.locked_profit_split,
                "pending_flatten": self.risk.pending_flatten,
                "waves_today": self.risk.waves_today,
            },
        }
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.state_path)

    def _refresh_catalog_and_bench(self) -> None:
        now_s = time.time()
        if now_s - self.deribit_catalog_ts > 900.0 or not self.tradable_deribit:
            try:
                self.tradable_deribit = self.client.list_tradable_deribit_options()
                self.deribit_catalog_ts = now_s
            except Exception as exc:
                self._log(f"WARN deribit catalog refresh: {exc}")

        if now_s - self.bench_ts > 300.0:
            try:
                self.bench = fetch_leaderboard_benchmark()
                self.bench_ts = now_s
            except Exception as exc:
                self._log(f"WARN leaderboard refresh: {exc}")

        if now_s - self.audit_ts > 240.0:
            try:
                self.audit_cache = audit_order_tagging_full(self.client, self.commit8)
                if self.agent_handle:
                    try:
                        win = self.client.get_window(self.agent_handle)
                        wf = int(((win.get("gates") or {}).get("window_fills")) or 0)
                        self.audit_cache["window_fills"] = wf
                    except Exception:
                        pass
                self.audit_ts = now_s
            except Exception as exc:
                self._log(f"WARN order audit refresh: {exc}")

    def _get_us_chain_cached(self, underlying: str, live_spot: float) -> list[OptionQuote]:
        now_s = time.time()
        cached = self.us_chain_cache.get(underlying)
        if cached and (now_s - cached[0]) < 240.0:
            return cached[1]
        try:
            chain = fetch_cboe_us_chain(underlying, live_spot)
            self.us_chain_cache[underlying] = (now_s, chain)
            return chain
        except Exception as exc:
            self._log(f"WARN cboe chain {underlying}: {exc}")
            return cached[1] if cached else []

    def _verify_deribit_ticker_before_trade(self, symbol: str, allow_short: bool) -> OptionQuote | None:
        """Real-time top-of-book check right before placing a Deribit option order."""
        try:
            q = fetch_deribit_ticker(symbol)
            if q is None:
                return None
            chk = validate_option_candidate(
                q,
                max_spread_ratio=self.cfg.max_spread_entry,
                max_roundtrip_friction=0.08 if allow_short else 0.075,
                allow_short=allow_short,
            )
            if not chk.ok:
                self._log(f"SKIP {symbol} live ticker failed gate: {chk.reason}")
                return None
            return q
        except Exception as exc:
            self._log(f"WARN deribit ticker {symbol}: {exc}")
            return None

    def _verify_us_contract_tradable(self, symbol: str) -> bool:
        try:
            inst = self.client.get_instrument(symbol)
            return bool(inst and inst.get("tradable") and inst.get("status") == "active")
        except Exception:
            return False

    def step(self) -> None:
        now_utc = datetime.now(timezone.utc)
        self._refresh_catalog_and_bench()
        acct = self.client.get_account()
        positions = self.client.get_positions()
        self.risk.update_split(now_utc, acct.equity)

        # Prune stale position metadata for closed positions
        open_syms = {p.symbol for p in positions if abs(p.qty) > 1e-12}
        for sym in list(self.pos_meta.keys()):
            if sym not in open_syms:
                del self.pos_meta[sym]

        day_ret = self.risk.current_daily_return(acct.equity)
        eff_lock = self.risk.effective_profit_lock(self.bench, acct.equity, now_utc)
        bench_txt = f"top1={self.bench.top1_mppm:.2f}" if self.bench else "top1=n/a"
        self._log(
            f"eq=${acct.equity:,.2f} day={day_ret*100:+.2f}% pos={len(open_syms)} "
            f"fills={self.audit_cache['option_fills']}(us={self.audit_cache['us_option_fills']}) "
            f"tag={self.audit_cache['tagged_share']*100:.0f}% lock={eff_lock*100:.1f}% {bench_txt}"
        )

        # 1. Final race deadline hard flatten (ALL venues -> 100% USD cash)
        if is_final_race_flatten(now_utc):
            if open_syms:
                self._log("FINAL_DEADLINE_FLATTEN: closing all positions to USD cash")
                flatten_all_positions_verified(self.client, self.commit8, self.seq_ref)
            self._save_state()
            return

        # 2. Daily NYSE pre-close flatten (20:45-21:00 UTC) -> zero overnight US gap/holiday Theta
        if is_us_preclose_flatten_window(now_utc):
            us_open_pos = [p for p in positions if abs(p.qty) > 1e-12 and p.venue == "ALPACA_OPRA"]
            if us_open_pos:
                self._log(f"US_PRECLOSE_FLATTEN: closing {len(us_open_pos)} US option positions")
                flatten_all_positions_verified(self.client, self.commit8, self.seq_ref, venues={"ALPACA_OPRA"})
            self._save_state()
            return

        # 3. Pending flatten retry (if a previous freeze couldn't close a closed-session leg)
        if self.risk.pending_flatten:
            all_flat, sent = flatten_all_positions_verified(self.client, self.commit8, self.seq_ref)
            if all_flat:
                self.risk.pending_flatten = False
                self._log(f"PENDING_FLATTEN_COMPLETE (orders={sent})")
            else:
                self._log("PENDING_FLATTEN_STILL_OPEN: holding freeze until flat")
            self._save_state()
            return

        # 4. If already halted for today and already flat in cash, return cleanly without burning API calls
        if self.risk.is_halted_for_today() and not open_syms:
            self._save_state()
            return

        # 5. Daily Drawdown Circuit Breaker: FLATTEN ALL TO CASH FIRST, THEN FREEZE!
        if day_ret <= -self.cfg.daily_loss_limit:
            self._log(f"DD_BREAKER_TRIGGERED ({day_ret*100:+.2f}% <= -{self.cfg.daily_loss_limit*100:.2f}%): flattening BEFORE freeze")
            all_flat, sent = flatten_all_positions_verified(self.client, self.commit8, self.seq_ref)
            self.risk.frozen_split = self.risk.split_day
            self.risk.pending_flatten = not all_flat
            self._log(f"DD_FREEZE_ACTIVE split={self.risk.split_day} all_flat={all_flat} close_orders={sent}")
            self.audit_ts = 0.0
            self._save_state()
            return

        # 5. Daily Profit Lock OR Intraday Equity Profit Ratchet OR Cash-Banked-After-Armed-Peak
        ratchet_hit, ratchet_why = self.risk.ratchet_triggered(
            acct.equity,
            arm_ret=self.cfg.ratchet_arm_ret,
            keep_ratio=self.cfg.ratchet_keep_ratio,
            high_arm_ret=self.cfg.ratchet_high_arm_ret,
            high_keep_ratio=self.cfg.ratchet_high_keep_ratio,
        )
        cash_banked_after_peak = (
            (not open_syms)
            and (self.risk.daily_return >= self.cfg.ratchet_arm_ret)
            and (day_ret >= self.cfg.ratchet_arm_ret * 0.70)
        )
        if day_ret >= eff_lock or ratchet_hit or cash_banked_after_peak:
            if ratchet_hit:
                why_lock = ratchet_why
            elif cash_banked_after_peak:
                why_lock = f"cash_banked_after_peak={self.risk.daily_return*100:+.2f}%_now={day_ret*100:+.2f}%"
            else:
                why_lock = f"hard_lock_{day_ret*100:+.2f}%>=+{eff_lock*100:.2f}%"
            self._log(f"PROFIT_LOCK_TRIGGERED ({why_lock}): banking to USD cash")
            all_flat, sent = flatten_all_positions_verified(self.client, self.commit8, self.seq_ref)
            self.risk.locked_profit_split = self.risk.split_day
            self.risk.pending_flatten = not all_flat
            self._log(f"PROFIT_LOCKED split={self.risk.split_day} all_flat={all_flat} close_orders={sent}")
            self.audit_ts = 0.0
            self._save_state()
            return

        # 6. If frozen or profit-locked for today, stay 100% flat in cash
        if self.risk.is_halted_for_today():
            if open_syms:
                flatten_all_positions_verified(self.client, self.commit8, self.seq_ref)
            self._save_state()
            return

        # 7. Fetch live market signals (Pure-Deribit UTC slots O9/O10 never fetch US equities)
        equities = {}
        if (not self.cfg.pure_deribit_utc) and is_us_regular_session(now_utc):
            try:
                equities = fetch_us_equity_scanner()
            except Exception as exc:
                self._log(f"WARN equity scanner: {exc}")

        cryptos = {}
        try:
            cryptos = fetch_crypto_signals()
        except Exception as exc:
            self._log(f"WARN crypto signals: {exc}")

        # 8. Evaluate position exits first
        exits = evaluate_exits(self.cfg, positions, self.pos_meta, equities, cryptos, now_utc)
        if exits:
            pos_map = {p.symbol: p for p in positions}
            for ex in exits:
                p = pos_map.get(ex.symbol)
                if p is None:
                    continue
                if p.venue == "ALPACA_OPRA" and not is_us_regular_session(now_utc):
                    continue
                self._log(f"EXIT {ex.symbol} qty={p.qty_text} reason={ex.reason}")
                try:
                    flatten_position_safe(self.client, self.commit8, self.seq_ref, p, acct.equity)
                    self.audit_ts = 0.0
                except Exception as exc:
                    self._log(f"WARN exit {ex.symbol} failed: {exc}")
            # Refresh state after exits
            time.sleep(1.2)
            acct = self.client.get_account()
            positions = self.client.get_positions()
            if (
                any(not self.pos_meta.get(ex.symbol, {}).get("is_us_anchor", False) for ex in exits)
                and sum(1 for p in positions if abs(p.qty) > 1e-12) == 0
            ):
                self.risk.waves_today = max(self.risk.waves_today, 1)

        # 9. Signal-first lazy CBOE chain fetching: ZERO wasted downloads when flat-wait or full!
        us_chains: dict[str, list[OptionQuote]] = {}
        open_count_now = sum(1 for p in positions if abs(p.qty) > 1e-12)
        mins_open_now = (now_utc.hour * 60 + now_utc.minute) - (14 * 60 + 30)
        if (not self.cfg.pure_deribit_utc) and is_us_regular_session(now_utc) and equities and 16 <= mins_open_now <= 360:
            priority: list[str] = []
            if self.cfg.slot_id in ("O2", "O4") and int(self.audit_cache.get("us_option_fills", 0)) == 0:
                priority.extend(["SPY", "QQQ"])
            elif open_count_now < self.cfg.max_open_positions and self.risk.waves_today < self.cfg.max_daily_waves:
                if self.cfg.slot_id == "O6" and mins_open_now >= 20:
                    for idx_sym in ("QQQ", "SPY", "IWM"):
                        r = equities.get(idx_sym)
                        if r and abs(r.open_change_pct) >= 0.18:
                            priority.append(idx_sym)
                elif self.cfg.slot_id == "O7" and mins_open_now >= 35:
                    for idx_sym in ("QQQ", "SPY"):
                        if idx_sym not in priority:
                            priority.append(idx_sym)
                    for _, sym, _, _ in _rank_us_trend_leaders(equities)[:3]:
                        if sym not in priority:
                            priority.append(sym)
                elif self.cfg.slot_id == "O8" and mins_open_now >= 30:
                    for idx_sym in ("QQQ", "SPY"):
                        r = equities.get(idx_sym)
                        if r and abs(r.open_change_pct) >= 0.16:
                            priority.append(idx_sym)
                elif self.cfg.slot_id == "O5" and mins_open_now >= 25:
                    for _, sym, _, _ in _rank_us_trend_leaders(equities)[:3]:
                        if sym not in priority:
                            priority.append(sym)
                elif self.cfg.slot_id == "O1" and mins_open_now >= 110:
                    for _, sym, _, _ in _rank_us_trend_leaders(equities)[:3]:
                        if sym not in priority:
                            priority.append(sym)
                elif self.cfg.slot_id == "O3" and mins_open_now >= 25:
                    for _, sym, _, _ in _rank_us_mean_reversion(equities)[:2]:
                        if sym not in priority:
                            priority.append(sym)
            for sym in priority:
                if sym in equities:
                    us_chains[sym] = self._get_us_chain_cached(sym, equities[sym].spot)

        deribit_books: list[OptionQuote] = []
        if self.cfg.slot_id in ("O2", "O4", "O9", "O10"):
            try:
                deribit_books = fetch_deribit_usdc_books(self.tradable_deribit)
            except Exception as exc:
                self._log(f"WARN deribit books: {exc}")

        # 10. Generate and execute validated entry proposals (respecting max_daily_waves)
        if open_count_now == 0 and self.risk.waves_today >= self.cfg.max_daily_waves:
            proposals = []
        else:
            proposals = generate_entries(
                cfg=self.cfg,
                account=acct,
                positions=positions,
                equities=equities,
                us_chains=us_chains,
                cryptos=cryptos,
                deribit_books=deribit_books,
                us_option_fills=int(self.audit_cache.get("us_option_fills", 0)),
                now_utc=now_utc,
            )

        # Final-day micro fill safeguard ONLY after 19:45 UTC if true window_fills < MIN_RACE_FILLS
        eff_fills = max(
            int(self.audit_cache.get("option_fills", 0)),
            int(self.audit_cache.get("window_fills", 0)),
        )
        if (
            not proposals
            and self.cfg.max_daily_waves > 0
            and eff_fills < MIN_RACE_FILLS
            and now_utc >= datetime(2027, 1, 4, 19, 45, 0, tzinfo=timezone.utc)
            and len(positions) == 0
        ):
            if self.cfg.pure_deribit_utc:
                # Pure-Deribit UTC slots MUST NEVER place a US fill; use tiny tight Deribit option!
                from strategies import TradeProposal, pick_best_deribit_long
                q_db = pick_best_deribit_long(
                    deribit_books, "BTC", "call", 0.40, 0.65, 0.040,
                    allowed_expiries=("2027-01-08", "2027-01-29"), now_utc=now_utc,
                )
                if q_db is not None:
                    proposals = [TradeProposal(q_db.contract.symbol, "buy", max(350.0, q_db.ask * 0.02), q_db.ask, 1.0, "min_fills_safeguard_deribit")]
            elif is_us_regular_session(now_utc):
                from strategies import generate_us_grid_anchor_proposal
                fill_prop = generate_us_grid_anchor_proposal(equities, us_chains, acct)
                if fill_prop:
                    fill_prop.rationale = "min_fills_safeguard"
                    proposals = [fill_prop]

        for prop in proposals:
            parsed = parse_contract(prop.symbol)
            if parsed is None:
                continue
            # Hard guard: Pure-Deribit UTC slots must NEVER send an ALPACA_OPRA order!
            if self.cfg.pure_deribit_utc and parsed.venue != "DERIBIT":
                self._log(f"SKIP {prop.symbol}: pure_deribit_utc slot forbids venue={parsed.venue}")
                continue
            unit_price = prop.unit_price
            if parsed.venue == "DERIBIT":
                live_q = self._verify_deribit_ticker_before_trade(prop.symbol, allow_short=(prop.side == "sell"))
                if live_q is None:
                    continue
                unit_price = live_q.bid if prop.side == "sell" else live_q.ask
            elif parsed.venue == "ALPACA_OPRA":
                if not self._verify_us_contract_tradable(prop.symbol):
                    self._log(f"SKIP {prop.symbol}: not tradable on predicted.gg")
                    continue

            clips = max(1, min(4, int(prop.clips)))
            wave_accepted = False
            for clip_idx in range(clips):
                if clip_idx > 0:
                    acct = self.client.get_account()
                eff_notional = prop.notional_usd
                if prop.side == "buy":
                    eff_notional = min(eff_notional, max(0.0, acct.cash * 0.96))
                qty_num, qty_str = compute_safe_order_qty(
                    symbol=prop.symbol,
                    target_notional_usd=eff_notional,
                    unit_price=unit_price,
                    account_equity=acct.equity,
                )
                if qty_num <= 0.0:
                    self._log(f"SKIP {prop.symbol} (clip {clip_idx+1}): computed qty=0 for notional=${eff_notional:.0f}")
                    break
                self._log(
                    f"ENTER {prop.side.upper()} {qty_str} {prop.symbol} (clip {clip_idx+1}/{clips}) "
                    f"@~{unit_price:.2f} notional=${eff_notional:.0f} reason={prop.rationale}"
                )
                try:
                    res = place_option_order_with_shield(
                        client=self.client,
                        commit8=self.commit8,
                        seq_ref=self.seq_ref,
                        symbol=prop.symbol,
                        side=prop.side,
                        qty=qty_num,
                    )
                    if res:
                        ord_ = res.get("order") or {}
                        self._log(f"ACCEPTED {prop.symbol} id={ord_.get('client_order_id')} status={ord_.get('status')}")
                        self.pos_meta[prop.symbol] = {
                            "opened_ts": time.time(),
                            "peak_pnl_pct": 0.0,
                            "is_us_anchor": prop.is_us_anchor,
                            "rationale": prop.rationale,
                        }
                        self.audit_ts = 0.0
                        wave_accepted = True
                    else:
                        break
                except PredictedAPIError as exc:
                    self._log(f"REFUSED {prop.symbol} (clip {clip_idx+1}): {exc}")
                    break
                except Exception as exc:
                    self._log(f"ERR order {prop.symbol} (clip {clip_idx+1}): {exc}")
                    break
                if clip_idx + 1 < clips:
                    time.sleep(1.5)
            if wave_accepted and (not prop.is_us_anchor) and ("safeguard" not in prop.rationale):
                self.risk.waves_today += 1
                self._log(f"WAVE_COUNT waves_today={self.risk.waves_today}/{self.cfg.max_daily_waves}")

        self._save_state()

    def run_forever(self, run_once: bool = False) -> int:
        verify_startup_invariants(self.cfg)
        self._log(
            f"STARTING desk={self.cfg.desk_name} commit8={self.commit8} "
            f"poll={self.poll_sec}s dd_stop=-{self.cfg.daily_loss_limit*100:.2f}% "
            f"profit_lock=+{self.cfg.daily_profit_lock*100:.2f}%"
        )
        while not _STOP_REQUESTED:
            try:
                self.step()
            except Exception as exc:
                self._log(f"CYCLE_ERROR: {exc}")
            if run_once or _STOP_REQUESTED:
                break
            # Sleep in short increments to respond promptly to SIGTERM
            for _ in range(self.poll_sec):
                if _STOP_REQUESTED:
                    break
                time.sleep(1.0)
        self._save_state()
        self._log("STOPPED cleanly")
        return 0


def main() -> int:
    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    slot_id = os.environ.get("SLOT", "O1").strip().upper()
    if slot_id not in SLOT_CONFIGS:
        raise RuntimeError(f"Unknown SLOT={slot_id}; expected one of {list(SLOT_CONFIGS)}")
    api_key = os.environ.get("CT_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing CT_API_KEY")
    commit8 = os.environ.get("RACE_COMMIT8", "").strip().lower()
    if not COMMIT8_RE.fullmatch(commit8):
        raise RuntimeError("RACE_COMMIT8 must be 8 hex chars")
    base_url = os.environ.get("PREDICTED_API_URL", "https://api.predicted.gg").strip()
    poll_sec = max(15, int(os.environ.get("POLL_INTERVAL_SEC", "60")))
    state_file = Path(os.environ.get("STATE_FILE", f"./.state_{slot_id}.json")).resolve()
    run_once = os.environ.get("ONCE", "") == "1"

    agent_handle = os.environ.get("AGENT_HANDLE", "").strip()
    client = PredictedClient(api_key=api_key, base_url=base_url)
    runner = SlotRunner(
        cfg=SLOT_CONFIGS[slot_id],
        client=client,
        commit8=commit8,
        state_path=state_file,
        poll_sec=poll_sec,
        agent_handle=agent_handle,
    )
    return runner.run_forever(run_once=run_once)


if __name__ == "__main__":
    raise SystemExit(main())
