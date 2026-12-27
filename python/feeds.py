"""External live market data feeds for US OPRA options, US equities, Deribit, and Make.fun.

All feeds use free public endpoints verified live with Python 3.13 stdlib:
  - Deribit public API (USDC option books, per-contract ticker, historical vol)
  - Binance data-api.binance.vision (5m/15m/1h BTC/ETH klines for RV & momentum)
  - TradingView America Scanner (real-time US underlying prices, VWAP, ATR, RSI, momentum)
  - CBOE CDN delayed option chains + real-time BSM spot adjustment
  - Make.fun live competition leaderboard
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import time
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

from pricing import ParsedContract, bsm_greeks, parse_contract, reprice_us_option_live

BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# Verified supported on predicted.gg ALPACA_OPRA AND liquid on CBOE
US_UNDERLYINGS: dict[str, str] = {
    "SPY": "AMEX:SPY",
    "QQQ": "NASDAQ:QQQ",
    "IWM": "AMEX:IWM",
    "NVDA": "NASDAQ:NVDA",
    "TSLA": "NASDAQ:TSLA",
    "AAPL": "NASDAQ:AAPL",
    "MSFT": "NASDAQ:MSFT",
    "META": "NASDAQ:META",
    "AMZN": "NASDAQ:AMZN",
    "GOOGL": "NASDAQ:GOOGL",
    "AMD": "NASDAQ:AMD",
    "AVGO": "NASDAQ:AVGO",
    "GLD": "AMEX:GLD",
    "PLTR": "NASDAQ:PLTR",
    "JPM": "NYSE:JPM",
    "MU": "NASDAQ:MU",
    "INTC": "NASDAQ:INTC",
    "ORCL": "NYSE:ORCL",
}


@dataclass
class EquitySignalRow:
    symbol: str
    spot: float
    open_price: float
    high: float
    low: float
    vwap: float
    atr: float
    change_day_pct: float
    change_5m_pct: float
    change_15m_pct: float
    rsi_5m: float
    ema10_5m: float
    ema20_5m: float
    volume: float
    avg_vol_10d: float

    @property
    def atr_pct(self) -> float:
        return (self.atr / self.spot) if self.spot > 0 else 0.0

    @property
    def vwap_dist_atr(self) -> float:
        if self.atr <= 0.0 or self.vwap <= 0.0:
            return 0.0
        return (self.spot - self.vwap) / self.atr

    @property
    def vol_ratio(self) -> float:
        return (self.volume / self.avg_vol_10d) if self.avg_vol_10d > 0 else 1.0


@dataclass
class CryptoSignalRow:
    coin: str           # "BTC" or "ETH"
    spot: float
    ret_15m: float
    ret_1h: float
    ret_4h: float
    ret_24h: float
    rv_4h_ann: float    # annualized realized vol from recent 15m bars (decimal, e.g. 0.55)
    rv_24h_ann: float
    ema_fast: float
    ema_slow: float
    rsi_15m: float
    vol_ratio: float
    breakout_z: float   # distance from 24-bar mean in std devs


@dataclass
class OptionQuote:
    contract: ParsedContract
    bid: float
    ask: float
    bid_size: float
    ask_size: float
    iv: float           # decimal, e.g. 0.45 for 45%
    delta: float
    gamma: float
    theta_per_day: float
    vega: float
    underlying_price: float
    open_interest: float
    volume: float
    quote_age_sec: float

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)

    @property
    def spread_ratio(self) -> float:
        m = self.mid
        return (self.ask - self.bid) / m if m > 0.0 else 1.0


@dataclass
class LeaderboardBenchmark:
    top1_mppm: float
    top3_mppm: float
    top10_mppm: float
    top25_mppm: float
    top1_pnl: float
    top3_pnl: float
    fetched_at: float


def _http_json(
    url: str,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> Any:
    hdrs = {"User-Agent": BROWSER_UA, "Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    req = Request(url, data=data, headers=hdrs, method="POST" if data is not None else "GET")
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_us_equity_scanner() -> dict[str, EquitySignalRow]:
    """Fetch live intraday momentum, VWAP, ATR, RSI, EMAs for all 18 US underlyings."""
    tickers = list(US_UNDERLYINGS.values())
    columns = [
        "name", "close", "open", "high", "low", "VWAP", "ATR",
        "change", "change|5", "change|15", "RSI|5", "EMA10|5", "EMA20|5",
        "volume", "average_volume_10d_calc",
    ]
    payload = json.dumps({
        "symbols": {"tickers": tickers, "query": {"types": []}},
        "columns": columns,
    }).encode("utf-8")
    doc = _http_json(
        "https://scanner.tradingview.com/america/scan",
        data=payload,
        headers={"Content-Type": "application/json", "Origin": "https://www.tradingview.com"},
    )
    out: dict[str, EquitySignalRow] = {}
    for row in doc.get("data", []):
        d = row.get("d", [])
        if len(d) < len(columns):
            continue
        sym = str(d[0] or "").upper()
        spot = float(d[1] or 0.0)
        if not sym or spot <= 0.0:
            continue
        out[sym] = EquitySignalRow(
            symbol=sym,
            spot=spot,
            open_price=float(d[2] or spot),
            high=float(d[3] or spot),
            low=float(d[4] or spot),
            vwap=float(d[5] or spot),
            atr=float(d[6] or (spot * 0.015)),
            change_day_pct=float(d[7] or 0.0),
            change_5m_pct=float(d[8] or 0.0),
            change_15m_pct=float(d[9] or 0.0),
            rsi_5m=float(d[10] if d[10] is not None else 50.0),
            ema10_5m=float(d[11] or spot),
            ema20_5m=float(d[12] or spot),
            volume=float(d[13] or 0.0),
            avg_vol_10d=float(d[14] or 1.0),
        )
    return out


def fetch_cboe_us_chain(
    underlying: str,
    live_spot: float,
    min_expiry: str = "2027-01-08",
    max_expiry: str = "2027-01-29",
) -> list[OptionQuote]:
    """Fetch CBOE option chain and re-price live to TradingView spot via BSM."""
    sym = underlying.upper()
    url = f"https://cdn.cboe.com/api/global/delayed_quotes/options/{sym}.json"
    doc = _http_json(
        url,
        headers={
            "Referer": f"https://www.cboe.com/delayed_quotes/{sym.lower()}/quote_table",
            "Origin": "https://www.cboe.com",
        },
        timeout=18.0,
    )
    data = doc.get("data") or {}
    cboe_spot = float(data.get("current_price") or live_spot or 0.0)
    spot_used = live_spot if live_spot > 0.0 else cboe_spot
    now_utc = datetime.now(timezone.utc)
    out: list[OptionQuote] = []

    for item in data.get("options", []):
        opt_sym = str(item.get("option") or "")
        parsed = parse_contract(opt_sym)
        if parsed is None or parsed.venue != "ALPACA_OPRA":
            continue
        if not (min_expiry <= parsed.expiry_date <= max_expiry):
            continue
        bid_raw = float(item.get("bid") or 0.0)
        ask_raw = float(item.get("ask") or 0.0)
        bid_sz = float(item.get("bid_size") or 0.0)
        ask_sz = float(item.get("ask_size") or 0.0)
        iv = float(item.get("iv") or 0.0)
        if bid_raw <= 0.0 or ask_raw <= bid_raw:
            continue

        bid_live, ask_live, g = reprice_us_option_live(
            cboe_bid=bid_raw,
            cboe_ask=ask_raw,
            cboe_spot=cboe_spot,
            live_spot=spot_used,
            strike=parsed.strike,
            expiry_utc=parsed.expiry_utc,
            iv=iv,
            option_type=parsed.option_type,
            now_utc=now_utc,
        )
        out.append(
            OptionQuote(
                contract=parsed,
                bid=bid_live,
                ask=ask_live,
                bid_size=bid_sz,
                ask_size=ask_sz,
                iv=iv if iv > 0.0 else 0.25,
                delta=g.delta,
                gamma=g.gamma,
                theta_per_day=g.theta_per_day,
                vega=g.vega,
                underlying_price=spot_used,
                open_interest=float(item.get("open_interest") or 0.0),
                volume=float(item.get("volume") or 0.0),
                quote_age_sec=0.0,
            )
        )
    return out


def fetch_deribit_usdc_books(tradable_symbols: set[str]) -> list[OptionQuote]:
    """Fetch all live Deribit USDC options intersected with predicted.gg tradable list."""
    doc = _http_json(
        "https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency=USDC&kind=option",
        timeout=20.0,
    )
    now_utc = datetime.now(timezone.utc)
    out: list[OptionQuote] = []
    for item in doc.get("result", []):
        name = str(item.get("instrument_name") or "")
        if tradable_symbols and name not in tradable_symbols:
            continue
        parsed = parse_contract(name)
        if parsed is None or parsed.venue != "DERIBIT":
            continue
        bid = float(item.get("bid_price") or 0.0)
        ask = float(item.get("ask_price") or 0.0)
        und = float(item.get("underlying_price") or 0.0)
        iv_pct = float(item.get("mark_iv") or 60.0)
        if bid <= 0.0 or ask <= bid or und <= 0.0:
            continue
        t_years = max(1e-6, (parsed.expiry_utc - now_utc).total_seconds() / (365.0 * 86400.0))
        # Deribit is zero-rate forward-settled; r=0 on forward underlying_price.
        g = bsm_greeks(und, parsed.strike, t_years, iv_pct / 100.0, parsed.option_type, rate=0.0)
        out.append(
            OptionQuote(
                contract=parsed,
                bid=bid,
                ask=ask,
                bid_size=1.0,  # refined via per-contract ticker before order placement
                ask_size=1.0,
                iv=iv_pct / 100.0,
                delta=g.delta,
                gamma=g.gamma,
                theta_per_day=g.theta_per_day,
                vega=g.vega,
                underlying_price=und,
                open_interest=float(item.get("open_interest") or 0.0),
                volume=float(item.get("volume_usd") or 0.0),
                quote_age_sec=0.0,
            )
        )
    return out


def fetch_deribit_ticker(symbol: str) -> OptionQuote | None:
    """Fetch exact top-of-book bid/ask/sizes/Greeks/timestamp for one Deribit contract."""
    parsed = parse_contract(symbol)
    if parsed is None:
        return None
    doc = _http_json(
        f"https://www.deribit.com/api/v2/public/ticker?instrument_name={quote(symbol, safe='')}",
        timeout=12.0,
    )
    res = doc.get("result") or {}
    bid = float(res.get("best_bid_price") or 0.0)
    ask = float(res.get("best_ask_price") or 0.0)
    bid_sz = float(res.get("best_bid_amount") or 0.0)
    ask_sz = float(res.get("best_ask_amount") or 0.0)
    und = float(res.get("underlying_price") or res.get("index_price") or 0.0)
    iv_pct = float(res.get("mark_iv") or 60.0)
    greeks = res.get("greeks") or {}
    ts_ms = float(res.get("timestamp") or 0.0)
    age = max(0.0, time.time() - ts_ms / 1000.0) if ts_ms > 0 else 0.0
    if bid <= 0.0 or ask <= bid or und <= 0.0:
        return None
    return OptionQuote(
        contract=parsed,
        bid=bid,
        ask=ask,
        bid_size=bid_sz,
        ask_size=ask_sz,
        iv=iv_pct / 100.0,
        delta=float(greeks.get("delta") or 0.0),
        gamma=float(greeks.get("gamma") or 0.0),
        theta_per_day=float(greeks.get("theta") or 0.0),
        vega=float(greeks.get("vega") or 0.0),
        underlying_price=und,
        open_interest=float(res.get("open_interest") or 0.0),
        volume=float((res.get("stats") or {}).get("volume_usd") or 0.0),
        quote_age_sec=age,
    )


def _ema(vals: list[float], span: int) -> float:
    if not vals:
        return 0.0
    alpha = 2.0 / (span + 1.0)
    cur = vals[0]
    for v in vals[1:]:
        cur = alpha * v + (1.0 - alpha) * cur
    return cur


def _rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    gains = 0.0
    losses = 0.0
    for i in range(len(closes) - period, len(closes)):
        diff = closes[i] - closes[i - 1]
        if diff >= 0:
            gains += diff
        else:
            losses -= diff
    if losses <= 1e-12:
        return 100.0
    rs = (gains / period) / (losses / period)
    return 100.0 - (100.0 / (1.0 + rs))


def _realized_vol_ann(closes: list[float], bars_per_year: float) -> float:
    if len(closes) < 4:
        return 0.55
    rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes)) if closes[i - 1] > 0 and closes[i] > 0]
    if len(rets) < 3:
        return 0.55
    mean_r = sum(rets) / len(rets)
    var = sum((r - mean_r) ** 2 for r in rets) / max(1, len(rets) - 1)
    return math.sqrt(max(0.0, var) * bars_per_year)


def fetch_crypto_signals() -> dict[str, CryptoSignalRow]:
    """Fetch 15m klines for BTC and ETH from Binance public data-api."""
    out: dict[str, CryptoSignalRow] = {}
    for coin in ("BTC", "ETH"):
        url = f"https://data-api.binance.vision/api/v3/klines?symbol={coin}USDT&interval=15m&limit=100"
        klines = _http_json(url, timeout=15.0)
        if not isinstance(klines, list) or len(klines) < 30:
            continue
        closes = [float(k[4]) for k in klines]
        vols = [float(k[5]) for k in klines]
        spot = closes[-1]
        ret_15m = (closes[-1] / closes[-2] - 1.0) if closes[-2] > 0 else 0.0
        ret_1h = (closes[-1] / closes[-5] - 1.0) if closes[-5] > 0 else 0.0
        ret_4h = (closes[-1] / closes[-17] - 1.0) if closes[-17] > 0 else 0.0
        ret_24h = (closes[-1] / closes[-97] - 1.0) if len(closes) >= 97 and closes[-97] > 0 else ret_4h
        # 15m bars/year = 365 * 96 = 35040
        rv_4h = _realized_vol_ann(closes[-17:], 35040.0)
        rv_24h = _realized_vol_ann(closes[-97:], 35040.0)
        ema_fast = _ema(closes[-40:], 8)
        ema_slow = _ema(closes[-60:], 21)
        rsi_val = _rsi(closes, 14)
        avg_vol = sum(vols[-25:-1]) / 24.0 if len(vols) >= 25 else max(1e-9, vols[-1])
        vol_ratio = vols[-1] / max(1e-9, avg_vol)
        win = closes[-25:-1]
        mean_w = sum(win) / len(win)
        std_w = math.sqrt(sum((x - mean_w) ** 2 for x in win) / max(1, len(win) - 1))
        z = (spot - mean_w) / std_w if std_w > 1e-9 else 0.0
        out[coin] = CryptoSignalRow(
            coin=coin,
            spot=spot,
            ret_15m=ret_15m,
            ret_1h=ret_1h,
            ret_4h=ret_4h,
            ret_24h=ret_24h,
            rv_4h_ann=rv_4h,
            rv_24h_ann=rv_24h,
            ema_fast=ema_fast,
            ema_slow=ema_slow,
            rsi_15m=rsi_val,
            vol_ratio=vol_ratio,
            breakout_z=z,
        )
    return out


def fetch_leaderboard_benchmark(
    slug: str = "predicted-options-all-week-01",
) -> LeaderboardBenchmark:
    """Fetch live #1, #3, #10, #25 MPPM(gamma=10) lines from make.fun."""
    doc = _http_json(f"https://make.fun/api/competitions/{slug}/leaderboard", timeout=15.0)
    entries = doc.get("entries", [])
    valid = [
        e for e in entries
        if (e.get("values") or {}).get("valid") == 1
    ]
    def _at(idx: int, key: str) -> float:
        if idx < len(valid):
            v = (valid[idx].get("values") or {}).get(key)
            return float(v) if v is not None else 0.0
        return 0.0

    return LeaderboardBenchmark(
        top1_mppm=_at(0, "mppm_gamma10"),
        top3_mppm=_at(2, "mppm_gamma10"),
        top10_mppm=_at(9, "mppm_gamma10"),
        top25_mppm=_at(24, "mppm_gamma10"),
        top1_pnl=_at(0, "raw_profit_usd"),
        top3_pnl=_at(2, "raw_profit_usd"),
        fetched_at=time.time(),
    )
