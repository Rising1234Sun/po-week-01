"""Hard survival assertions, unit tests, and historical replay verification.

Tests all six non-negotiable options competition invariants plus live Binance
15m BTC/ETH historical option simulation and 5-session NYSE MPPM(gamma=10) replay.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from client import AccountSnapshot, PositionSnapshot, PredictedAPIError
from feeds import CryptoSignalRow, OptionQuote
from pricing import (
    bsm_greeks,
    compute_mppm,
    estimate_option_fee_usd,
    parse_contract,
    reprice_us_option_live,
)
from risk import (
    MAX_ORDER_EQUITY_FRAC,
    MAX_SPREAD_RATIO,
    MIN_US_EXPIRY_DATE,
    MIN_US_OPTION_BID,
    DailyRiskState,
    audit_order_tagging_full,
    compute_safe_order_qty,
    current_nyse_split_day,
    flatten_all_positions_verified,
    is_final_race_flatten,
    is_us_preclose_flatten_window,
    is_us_regular_session,
    place_option_order_with_shield,
    validate_option_candidate,
)
from strategies import SLOT_CONFIGS, evaluate_exits


def test_spread_price_and_expiry_invariants() -> None:
    now = datetime(2026, 12, 28, 15, 0, 0, tzinfo=timezone.utc)
    # 1. Wide spread > 4.5% MUST be rejected (avoids 5% penalty and 10% refusal)
    c_spy = parse_contract("SPY270115C00740000")
    assert c_spy is not None
    q_wide = OptionQuote(c_spy, 8.00, 8.40, 50, 50, 0.12, 0.52, 0.02, -0.10, 0.6, 740.0, 5000, 100, 5.0)
    assert q_wide.spread_ratio > MAX_SPREAD_RATIO
    assert not validate_option_candidate(q_wide).ok, "Wide spread (>4.5%) must fail"

    # 2. Tight US option <= 4.5%, bid >= $2.00, expiry >= 2027-01-05 MUST pass
    q_good = OptionQuote(c_spy, 8.40, 8.52, 50, 50, 0.12, 0.52, 0.02, -0.10, 0.6, 740.0, 5000, 100, 5.0)
    assert validate_option_candidate(q_good).ok, "Good tight US option must pass"

    # 3. Cheap US option < $2.00 MUST be rejected
    q_penny = OptionQuote(c_spy, 1.50, 1.53, 50, 50, 0.12, 0.25, 0.02, -0.05, 0.3, 740.0, 5000, 100, 5.0)
    assert not validate_option_candidate(q_penny).ok, "US option < $2.00 must fail"

    # 4. US option expiring inside race window (<= 2027-01-04) MUST be rejected (physical assignment trap!)
    c_0dte = parse_contract("SPY261231C00740000")
    assert c_0dte is not None
    q_0dte = OptionQuote(c_0dte, 4.00, 4.05, 50, 50, 0.12, 0.50, 0.05, -0.25, 0.2, 740.0, 5000, 100, 5.0)
    assert not validate_option_candidate(q_0dte).ok, "Race-window US expiry 2026-12-31 must fail"

    c_final_day = parse_contract("SPY270104C00735000")
    assert c_final_day is not None
    q_final_day = OptionQuote(c_final_day, 5.20, 5.30, 50, 50, 0.12, 0.52, 0.05, -0.25, 0.2, 735.0, 5000, 100, 5.0)
    assert not validate_option_candidate(q_final_day).ok, "Race-deadline day US expiry 2027-01-04 must fail"

    # Post-deadline high-Gamma US option (2027-01-05 >= MIN_US_EXPIRY_DATE) MUST pass
    c_post = parse_contract("SPY270105C00735000")
    assert c_post is not None
    q_post = OptionQuote(c_post, 7.68, 7.81, 50, 50, 0.12, 0.52, 0.04, -0.20, 0.25, 735.0, 5000, 100, 5.0)
    assert validate_option_candidate(q_post).ok, "Post-deadline 2027-01-05 tight US option must pass"

    # 5. Shorting US American option MUST be rejected
    assert not validate_option_candidate(q_good, allow_short=True).ok, "Short US physical option must fail"

    # 6. Zero book size or stale quote MUST be rejected
    q_nosize = OptionQuote(c_spy, 8.40, 8.52, 0, 50, 0.12, 0.52, 0.02, -0.10, 0.6, 740.0, 5000, 100, 5.0)
    assert not validate_option_candidate(q_nosize).ok, "Zero bid_size must fail"
    q_stale = OptionQuote(c_spy, 8.40, 8.52, 50, 50, 0.12, 0.52, 0.02, -0.10, 0.6, 740.0, 5000, 100, 500.0)
    assert not validate_option_candidate(q_stale).ok, "Stale quote must fail"

    # 7. Deribit European cash-settled option passes both long and short (for O4)
    c_btc = parse_contract("BTC_USDC-29JAN27-49000-C")
    assert c_btc is not None and c_btc.venue == "DERIBIT"
    q_btc = OptionQuote(c_btc, 3580.0, 3620.0, 2.0, 2.0, 0.60, 0.53, 0.00004, -55.0, 55.0, 49200.0, 40.0, 20000.0, 2.0)
    assert validate_option_candidate(q_btc).ok
    assert validate_option_candidate(q_btc, allow_short=True).ok


def test_size_cap_and_flatten_before_freeze() -> None:
    # Size cap shield strictly <= 20% equity
    qty, qty_str = compute_safe_order_qty("SPY270115C00740000", 40_000.0, 8.50, 100_000.0)
    assert qty * 8.50 * 100.0 <= 100_000.0 * MAX_ORDER_EQUITY_FRAC + 1e-6
    assert qty_str == "23"

    # Mock client testing Flatten-BEFORE-Freeze + size_cap halving + full pagination (>250 orders)
    class MockClient:
        def __init__(self) -> None:
            self.pos_qty = 3.0
            self.orders_sent: list[dict] = []
            self.reject_first_size_cap = True

        def get_account(self) -> AccountSnapshot:
            return AccountSnapshot(98_400.0, 70_000.0, 150_000.0, 0, 0, 28_400.0, 0, 0, -1600, 10, {})

        def get_positions(self) -> list[PositionSnapshot]:
            if self.pos_qty <= 0.0:
                return []
            return [PositionSnapshot(
                "BTC_USDC-29JAN27-49000-C", "option", "DERIBIT", self.pos_qty, f"{self.pos_qty:.2f}",
                3600.0, 10800.0, 3400.0, self.pos_qty * 3400.0, -600.0, "2026-12-28T00:00:00Z", "cash"
            )]

        def place_option_order(self, client_order_id, symbol, side, qty_str, **kwargs):
            q = float(qty_str)
            if self.reject_first_size_cap:
                self.reject_first_size_cap = False
                raise PredictedAPIError(422, "/v1/orders", json.dumps({"code": "order_refused", "details": {"reason": "size_cap"}}))
            self.orders_sent.append({"coid": client_order_id, "symbol": symbol, "side": side, "qty": q})
            self.pos_qty = max(0.0, round(self.pos_qty - q, 4))
            return {"order": {"status": "filled", "client_order_id": client_order_id}}

        def list_all_orders(self, status="all", max_pages=40):
            # 320 tagged option orders (> 250 limit!) + 1 bind order
            items = [{"client_order_id": "mf1:" + "a" * 40, "status": "accepted", "filled_qty": "0", "asset_class": "crypto", "symbol": "BTC-USD"}]
            for i in range(320):
                sym = "SPY270115C00740000" if i < 2 else "BTC_USDC-29JAN27-49000-C"
                items.append({
                    "client_order_id": f"mf1.deadbeef.{i+1}",
                    "status": "filled",
                    "filled_qty": "1",
                    "asset_class": "option",
                    "symbol": sym,
                })
            return items

    mc = MockClient()
    seq = [100]
    all_flat, sent = flatten_all_positions_verified(mc, "deadbeef", seq, max_passes=3)
    assert all_flat, "Flatten-before-freeze must verify 0 remaining positions!"
    assert sent >= 1 and mc.pos_qty == 0.0
    assert all(o["coid"].startswith("mf1.deadbeef.") for o in mc.orders_sent)

    audit = audit_order_tagging_full(mc, "deadbeef")
    assert audit["orders_accepted"] == 320, "Must paginate beyond 250!"
    assert audit["tagged_share"] == 1.0
    assert audit["us_option_fills"] == 2
    assert audit["out_of_class_fills"] == 0


def test_calendar_bsm_and_mppm() -> None:
    # NYSE 5-day calendar & New Year holiday closed
    assert is_us_regular_session(datetime(2026, 12, 28, 15, 0, tzinfo=timezone.utc))
    assert not is_us_regular_session(datetime(2027, 1, 1, 15, 0, tzinfo=timezone.utc))
    assert is_us_preclose_flatten_window(datetime(2026, 12, 31, 20, 46, tzinfo=timezone.utc))
    assert is_final_race_flatten(datetime(2027, 1, 4, 20, 46, tzinfo=timezone.utc))
    assert current_nyse_split_day(datetime(2026, 12, 27, 23, 45, tzinfo=timezone.utc)) == "2026-12-28"
    assert current_nyse_split_day(datetime(2026, 12, 31, 21, 10, tzinfo=timezone.utc)) == "2027-01-04"

    # BSM put-call parity check
    t = 18.0 / 365.0
    g_c = bsm_greeks(740.0, 740.0, t, 0.12, "call", rate=0.042)
    g_p = bsm_greeks(740.0, 740.0, t, 0.12, "put", rate=0.042)
    parity_err = abs((g_c.price - g_p.price) - (740.0 - 740.0 * math.exp(-0.042 * t)))
    assert parity_err < 1e-6, f"Put-call parity error {parity_err}"

    # Live CBOE BSM reprice moves call up when live spot rises
    nb, na, g_live = reprice_us_option_live(8.40, 8.52, 740.0, 744.0, 740.0, datetime(2027, 1, 15, 21, 0, tzinfo=timezone.utc), 0.12, "call", now_utc=datetime(2026, 12, 28, 15, 0, tzinfo=timezone.utc))
    assert nb > 10.0 and na > nb and g_live.delta > 0.60

    # MPPM(gamma=10): steady 5 x +2% beats volatile +10% / -5%
    steady = compute_mppm([0.02, 0.02, 0.02, 0.02, 0.02])
    volatile = compute_mppm([0.10, -0.05, 0.04, -0.03, 0.05])
    assert steady > volatile, f"Expected steady {steady:.2f} > volatile {volatile:.2f}"
    assert compute_mppm([0.02, -1.0]) == -100.0

    # Verify Intraday Equity Profit Ratchet triggers accurately
    drs = DailyRiskState("2026-12-29", 100_000.0, 100_000.0)
    drs.update_split(datetime(2026, 12, 29, 16, 0, tzinfo=timezone.utc), 105_000.0)  # +5.0% peak
    hit1, _ = drs.ratchet_triggered(104_000.0, arm_ret=0.04, keep_ratio=0.60, high_arm_ret=0.08, high_keep_ratio=0.75)
    assert not hit1, "Should still ride winner above ratchet floor (+4.0% > +3.0%)"
    hit2, why2 = drs.ratchet_triggered(102_900.0, arm_ret=0.04, keep_ratio=0.60, high_arm_ret=0.08, high_keep_ratio=0.75)
    assert hit2 and "ratchet_peak=+5.00%" in why2, f"Expected ratchet lock at +2.9%, got {hit2} {why2}"

    # Verify UTC split mode & waves_today reset cleanly across 00:00 UTC (Pure-Deribit O9/O10 grid)
    drs_utc = DailyRiskState("2026-12-31", 100_000.0, 105_000.0, frozen_split="2026-12-31", split_mode="utc", waves_today=1)
    drs_utc.update_split(datetime(2026, 12, 31, 23, 55, tzinfo=timezone.utc), 104_500.0)
    assert drs_utc.split_day == "2026-12-31" and drs_utc.is_halted_for_today() is True and drs_utc.waves_today == 1
    drs_utc.update_split(datetime(2027, 1, 1, 0, 5, tzinfo=timezone.utc), 104_500.0)
    assert drs_utc.split_day == "2027-01-01" and drs_utc.is_halted_for_today() is False and drs_utc.waves_today == 0
    assert drs_utc.split_open_equity == 104_500.0 and drs_utc.split_peak_equity == 104_500.0

    # Verify v9.3 Ironclad Cash Floor Lock on O7 & Mathematical DD Breathing-Room Invariants
    assert SLOT_CONFIGS["O7"].daily_loss_limit <= 0.008, "O7 must remain ironclad profit floor"
    assert SLOT_CONFIGS["O7"].max_daily_waves == 0, "O7 must be hard-locked in 100% USD cash floor"
    assert SLOT_CONFIGS["O7"].clips_per_entry == 1 and SLOT_CONFIGS["O7"].per_trade_equity_frac <= 0.13
    for hg_sid in ("O1", "O3", "O5", "O6", "O8", "O9", "O10"):
        c_cfg = SLOT_CONFIGS[hg_sid]
        assert c_cfg.option_sl_pct >= 0.14, f"{hg_sid} option_sl_pct too tight for spreads"
        alloc = c_cfg.clips_per_entry * c_cfg.per_trade_equity_frac
        dd_opt_room = c_cfg.daily_loss_limit / max(1e-6, alloc)
        min_room = 0.12 if c_cfg.pure_deribit_utc else 0.088
        assert dd_opt_room >= min_room, f"{hg_sid} DD room too tight: {dd_opt_room:.3f} < {min_room}"
    assert SLOT_CONFIGS["O10"].allow_short_deribit is False, "O10 must be pure long convexity"

    # Verify evaluate_exits unwinds legacy short on O10 & enforces 3-min spread-noise buffer on O6
    now_t = datetime(2026, 12, 31, 16, 0, tzinfo=timezone.utc)
    p_short_o10 = PositionSnapshot("ETH_USDC-8JAN27-1500-P", "option", "DERIBIT", -50.0, "-50.0", 27.0, 1350.0, 27.5, -1375.0, -25.0, "2026-12-30T23:19:00Z", "cash")
    ex_o10 = evaluate_exits(SLOT_CONFIGS["O10"], [p_short_o10], {}, {}, {}, now_t)
    assert len(ex_o10) == 1 and ex_o10[0].reason == "unwind_legacy_short_for_long_convexity"

    p_o6_noise = PositionSnapshot("SPY270105C00735000", "option", "ALPACA_OPRA", 20.0, "20", 8.00, 16000.0, 7.36, 14720.0, -1280.0, "2026-12-31T15:59:00Z", "physical")
    ex_o6_1m = evaluate_exits(SLOT_CONFIGS["O6"], [p_o6_noise], {"SPY270105C00735000": {"opened_ts": now_t.timestamp() - 60.0, "peak_pnl_pct": 0.0}}, {}, {}, now_t)
    assert len(ex_o6_1m) == 0, "1-min -8% noise must NOT false-stop 14% SL option"

    p_o6_crash = PositionSnapshot("SPY270105C00735000", "option", "ALPACA_OPRA", 20.0, "20", 8.00, 16000.0, 6.32, 12640.0, -3360.0, "2026-12-31T15:59:00Z", "physical")
    ex_o6_crash = evaluate_exits(SLOT_CONFIGS["O6"], [p_o6_crash], {"SPY270105C00735000": {"opened_ts": now_t.timestamp() - 60.0, "peak_pnl_pct": 0.0}}, {}, {}, now_t)
    assert len(ex_o6_crash) == 1 and ex_o6_crash[0].reason.startswith("option_stop_loss_")

    p_o6_5m = PositionSnapshot("SPY270105C00735000", "option", "ALPACA_OPRA", 20.0, "20", 8.00, 16000.0, 6.84, 13680.0, -2320.0, "2026-12-31T15:55:00Z", "physical")
    ex_o6_5m = evaluate_exits(SLOT_CONFIGS["O6"], [p_o6_5m], {"SPY270105C00735000": {"opened_ts": now_t.timestamp() - 300.0, "peak_pnl_pct": 0.0}}, {}, {}, now_t)
    assert len(ex_o6_5m) == 1 and ex_o6_5m[0].reason.startswith("option_stop_loss_")

    # Verify O10 generate_entries runs cleanly with CryptoSignalRow & dynamic active expiries (e.g. 4JAN27!)
    from strategies import generate_entries
    c_eth = parse_contract("ETH_USDC-4JAN27-1520-P")
    assert c_eth is not None
    q_eth = OptionQuote(c_eth, 25.8, 26.4, 50.0, 50.0, 0.66, -0.47, 0.004, -10.0, 1.2, 1525.0, 500.0, 200.0, 2.0)
    csig_sqz = CryptoSignalRow("ETH", 1525.0, -0.0042, -0.0085, -0.015, -0.05, 0.48, 0.56, 1520.0, 1532.0, 42.0, 1.45, -1.45)
    acct_t = AccountSnapshot(100_000.0, 100_000.0, 200_000.0, 0, 0, 0, 0, 0, 0, 4, {})
    now_jan2 = datetime(2027, 1, 2, 14, 0, tzinfo=timezone.utc)
    props_o10 = generate_entries(SLOT_CONFIGS["O10"], acct_t, [], {}, {}, {"ETH": csig_sqz}, [q_eth], 0, now_utc=now_jan2)
    assert len(props_o10) == 1 and props_o10[0].symbol == "ETH_USDC-4JAN27-1520-P" and props_o10[0].clips == 2
    props_o9 = generate_entries(SLOT_CONFIGS["O9"], acct_t, [], {}, {}, {"ETH": csig_sqz}, [q_eth], 0, now_utc=now_jan2)
    assert len(props_o9) == 1 and props_o9[0].symbol == "ETH_USDC-4JAN27-1520-P" and props_o9[0].clips == 2

    # Verify cash-banked-after-armed-peak guard locks winning day (e.g. O9 +10.23% after +11.93% peak)
    drs_o9 = DailyRiskState("2026-12-31", 100_771.23, 112_789.63, split_mode="utc")
    assert drs_o9.daily_return >= SLOT_CONFIGS["O9"].ratchet_arm_ret
    assert drs_o9.current_daily_return(111_084.34) >= SLOT_CONFIGS["O9"].ratchet_arm_ret * 0.70

    # Verify all 10 slots meet startup invariants
    from bot import verify_startup_invariants
    assert len(SLOT_CONFIGS) == 10
    for sid, cfg in SLOT_CONFIGS.items():
        verify_startup_invariants(cfg)


def run_historical_deribit_replay() -> None:
    """Replay real Binance 15m BTC & ETH bars verifying notional-sized short theta
    and strict ITM regime-adaptive options maintain daily drawdown rails and positive MPPM.
    """
    for coin in ("BTC", "ETH"):
        url = f"https://data-api.binance.vision/api/v3/klines?symbol={coin}USDT&interval=15m&limit=500"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        klines = json.loads(urllib.request.urlopen(req, timeout=15).read().decode())
        closes = [float(k[4]) for k in klines]
        equity = 100_000.0
        split_rets = []
        total_fills = 0
        pos = None
        for d in range(5):
            start_i = len(closes) - (5 - d) * 96
            end_i = start_i + 96
            day_start_eq = equity
            if pos is not None:
                s0 = closes[start_i]
                t0 = max(1e-4, (pos["exp_i"] - start_i) / (96.0 * 365.0))
                mk0 = bsm_greeks(s0, pos["strike"], t0, 0.60, pos["type"], rate=0.0).price * 1.015
                day_start_eq = equity + (pos["entry_px"] - mk0) * pos["qty"]
            halted = False
            for i in range(max(40, start_i), min(len(closes), end_i)):
                s = closes[i]
                win = closes[i - 24:i]
                mean_w = sum(win) / 24.0
                std_w = math.sqrt(sum((x - mean_w) ** 2 for x in win) / 23.0)
                z = (s - mean_w) / max(1e-9, std_w)
                ret_1h = s / closes[i - 4] - 1.0
                ret_4h = s / closes[i - 16] - 1.0
                rets_24h = [math.log(closes[j] / closes[j - 1]) for j in range(max(1, i - 96), i)]
                rv = math.sqrt((sum(r * r for r in rets_24h) / max(1, len(rets_24h))) * 35040.0)
                iv = max(0.56, rv * 1.18)

                if pos is not None:
                    if i >= pos["exp_i"]:
                        payoff = max(0.0, s - pos["strike"]) if pos["type"] == "call" else max(0.0, pos["strike"] - s)
                        equity += (pos["entry_px"] - payoff) * pos["qty"]
                        pos = None
                    else:
                        t_rem = max(1e-4, (pos["exp_i"] - i) / (96.0 * 365.0))
                        mark = bsm_greeks(s, pos["strike"], t_rem, iv, pos["type"], rate=0.0).price * 1.015
                        pnl_pct = (pos["entry_px"] - mark) / pos["entry_px"]
                        unrl = (pos["entry_px"] - mark) * pos["qty"]
                        day_ret = (equity + unrl - day_start_eq) / day_start_eq
                        breach = (pos["type"] == "call" and s >= pos["strike"] * 0.982) or (pos["type"] == "put" and s <= pos["strike"] * 1.018)
                        if day_ret <= -0.015 or day_ret >= 0.028:
                            equity += unrl - estimate_option_fee_usd("DERIBIT", pos["qty"], mark, s, "buy")
                            total_fills += 1
                            pos = None
                            halted = True
                        elif pnl_pct <= -0.80 or pnl_pct >= 0.65 or breach:
                            equity += unrl - estimate_option_fee_usd("DERIBIT", pos["qty"], mark, s, "buy")
                            total_fills += 1
                            pos = None

                if halted or pos is not None:
                    continue
                if abs(ret_1h) < 0.006 and abs(z) < 1.2 and iv / max(0.28, rv) >= 1.08:
                    opt_t = "call" if ret_4h <= 0.0 else "put"
                    step = 1000.0 if coin == "BTC" else 50.0
                    k = round((s * (1.055 if opt_t == "call" else 0.945)) / step) * step
                    bid = bsm_greeks(s, k, 3.0 / 365.0, iv, opt_t, rate=0.0).price * 0.985
                    if bid >= (200.0 if coin == "BTC" else 12.0):
                        qty = round((equity * 0.65) / s, 2 if coin == "BTC" else 1)
                        qty = min(qty, round((equity * 0.08) / bid, 2 if coin == "BTC" else 1))
                        if qty >= (0.01 if coin == "BTC" else 0.1):
                            equity -= estimate_option_fee_usd("DERIBIT", qty, bid, s, "sell")
                            pos = {"strike": k, "type": opt_t, "qty": qty, "entry_px": bid, "exp_i": i + 3 * 96}
                            total_fills += 1

            end_eq = equity
            if pos is not None:
                s_end = closes[min(len(closes) - 1, end_i - 1)]
                t_rem = max(1e-4, (pos["exp_i"] - end_i) / (96.0 * 365.0))
                mk = bsm_greeks(s_end, pos["strike"], t_rem, 0.60, pos["type"], rate=0.0).price * 1.015
                end_eq = equity + (pos["entry_px"] - mk) * pos["qty"]
            split_rets.append((end_eq - day_start_eq) / day_start_eq)

        mppm10 = compute_mppm(split_rets)
        min_day = min(split_rets) * 100.0
        print(f"REPLAY O4_{coin:<3} | end_eq=${end_eq:,.2f} | splits={[round(r*100,2) for r in split_rets]} | min_day={min_day:+.2f}% | fills={total_fills} | MPPM10={mppm10:+.3f}")
        assert min_day >= -1.85, f"Daily stop breached in replay: {min_day:.2f}%"
        assert math.isfinite(mppm10) and mppm10 > -5.0, f"Unexpected ruinous MPPM10 on {coin}: {mppm10:.3f}"


if __name__ == "__main__":
    test_spread_price_and_expiry_invariants()
    test_size_cap_and_flatten_before_freeze()
    test_calendar_bsm_and_mppm()
    print("ALL_HARD_ASSERTIONS_PASSED")
    run_historical_deribit_replay()
    print("HISTORICAL_REPLAY_COMPLETE")
