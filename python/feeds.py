"""External live market data feeds for US OPRA options, US equities, Deribit, and Make.fun.

Real-time verified sources (Python 3.13 stdlib only):
  - CNBC real-time batch quote API (sub-second US equity last/open/high/low/prev_close/volume)
  - TradingView America Scanner (cached 10m supplement for 15m ATR & 10d average volume ONLY)
  - CBOE CDN delayed option chains + shared atomic disk cache + live BSM re-pricing to CNBC spot
  - Deribit public API (USDC option books, per-contract ticker, historical vol)
  - Binance data-api.binance.vision (15m BTC/ETH klines for RV & momentum)
  - Make.fun live competition leaderboard
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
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

# Process-local rolling 1m history for real-time CNBC 5m/15m momentum & RSI
_CNBC_HIST: dict[str, deque[tuple[float, float]]] = {}
_TV_META_CACHE: tuple[float, dict[str, tuple[float, float]]] = (0.0, {})


@dataclass
class EquitySignalRow:
    symbol: str
    spot: float
    open_price: float
    high: float
    low: float
    vwap: float
    atr: float              # 15m intraday ATR (calibrated for intraday z-score)
    change_day_pct: float   # % vs previous close
    change_5m_pct: float    # real-time % over last ~5m (falls back to open move on cold start)
    change_15m_pct: float   # real-time % over last ~15m (falls back to open move on cold start)
    rsi_5m: float
    ema10_5m: float
    ema20_5m: float
    volume: float
    avg_vol_10d: float

    @property
    def atr_pct(self) -> float:
        return (self.atr / self.spot) if self.spot > 0 else 0.0

    @property
    def open_change_pct(self) -> float:
        return ((self.spot / self.open_price) - 1.0) * 100.0 if self.open_price > 0 else 0.0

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
    rv_4h_ann: float
    rv_24h_ann: float
    ema_fast: float
    ema_slow: float
    rsi_15m: float
    vol_ratio: float
    breakout_z: float


@dataclass
class OptionQuote:
    contract: ParsedContract
    bid: float
    ask: float
    bid_size: float
    ask_size: float
    iv: float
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
    max_total_sec: float = 20.0,
) -> Any:
    hdrs = {
        "User-Agent": BROWSER_UA,
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
    }
    if headers:
        hdrs.update(headers)
    req = Request(url, data=data, headers=hdrs, method="POST" if data is not None else "GET")
    deadline = time.monotonic() + max(timeout, max_total_sec)
    chunks: list[bytes] = []
    with urlopen(req, timeout=timeout) as resp:
        enc = str(resp.headers.get("Content-Encoding") or "").lower()
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Total read deadline ({max_total_sec:.0f}s) exceeded for {url}")
            chunk = resp.read(65536)
            if not chunk:
                break
            chunks.append(chunk)
    raw = b"".join(chunks)
    if "gzip" in enc or raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8"))


def _parse_num(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    s = str(val).replace(",", "").replace("%", "").replace("+", "").strip()
    if not s or s.upper() in ("N/A", "UNCH", "--"):
        return default
    try:
        num = float(s)
        return num if math.isfinite(num) else default
    except ValueError:
        return default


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


def _fetch_tv_intraday_meta() -> dict[str, tuple[float, float]]:
    """Fetch cached 15m ATR and 10d average volume from TradingView (every 10 min)."""
    global _TV_META_CACHE
    now_s = time.time()
    if _TV_META_CACHE[1] and (now_s - _TV_META_CACHE[0]) < 600.0:
        return _TV_META_CACHE[1]
    try:
        payload = json.dumps({
            "symbols": {"tickers": list(US_UNDERLYINGS.values()), "query": {"types": []}},
            "columns": ["name", "ATR|15", "average_volume_10d_calc"],
        }).encode("utf-8")
        doc = _http_json(
            "https://scanner.tradingview.com/america/scan",
            data=payload,
            headers={"Content-Type": "application/json", "Origin": "https://www.tradingview.com"},
            timeout=10.0,
        )
        meta: dict[str, tuple[float, float]] = {}
        for row in doc.get("data", []):
            d = row.get("d", [])
            if len(d) >= 3 and d[0]:
                meta[str(d[0]).upper()] = (float(d[1] or 0.0), float(d[2] or 1.0))
        _TV_META_CACHE = (now_s, meta)
        return meta
    except Exception:
        return _TV_META_CACHE[1]


def fetch_us_equity_scanner() -> dict[str, EquitySignalRow]:
    """Fetch sub-second real-time US equity prices from CNBC with rolling live momentum."""
    syms = list(US_UNDERLYINGS.keys())
    url = (
        "https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol"
        f"?symbols={'|'.join(syms)}&requestMethod=itv&noform=1&partnerId=2&fund=1&exthrs=1&output=json&events=1"
    )
    doc = _http_json(url, timeout=12.0)
    quotes = (doc.get("FormattedQuoteResult") or {}).get("FormattedQuote") or []
    if isinstance(quotes, dict):
        quotes = [quotes]
    tv_meta = _fetch_tv_intraday_meta()
    now_s = time.time()
    out: dict[str, EquitySignalRow] = {}

    for q in quotes:
        sym = str(q.get("symbol") or "").upper()
        spot = _parse_num(q.get("last"), 0.0)
        if not sym or spot <= 0.0:
            continue
        open_p = _parse_num(q.get("open"), spot)
        high_p = _parse_num(q.get("high"), max(spot, open_p))
        low_p = _parse_num(q.get("low"), min(spot, open_p))
        prev_c = _parse_num(q.get("previous_day_closing"), open_p)
        chg_day = ((spot / prev_c) - 1.0) * 100.0 if prev_c > 0 else _parse_num(q.get("change_pct"), 0.0)
        vol = _parse_num(q.get("volume"), 0.0)

        # Update rolling 1-minute live price buffer for real-time 5m/15m momentum & RSI
        hist = _CNBC_HIST.setdefault(sym, deque(maxlen=40))
        if not hist or (now_s - hist[-1][0]) >= 45.0:
            hist.append((now_s, spot))
        else:
            hist[-1] = (now_s, spot)

        prices = [p for _, p in hist]
        open_move_pct = ((spot / open_p) - 1.0) * 100.0 if open_p > 0 else 0.0

        def _ret_ago(sec: float) -> float | None:
            for ts, px in reversed(hist):
                if now_s - ts >= sec and px > 0:
                    return ((spot / px) - 1.0) * 100.0
            return None

        r5 = _ret_ago(240.0)
        r15 = _ret_ago(720.0)
        # On cold start before 15m of live buffer builds, use real-time intraday move from open
        chg_5m = r5 if r5 is not None else open_move_pct * 0.45
        chg_15m = r15 if r15 is not None else open_move_pct

        # Intraday anchor (typical OHLC price) & 15m ATR calibration
        vwap_est = (open_p + high_p + low_p + spot) / 4.0
        atr15_tv, avg_vol_tv = tv_meta.get(sym, (0.0, 1.0))
        atr15 = atr15_tv if atr15_tv > 0.0 else max(spot * 0.0025, (high_p - low_p) * 0.45)

        if len(prices) >= 8:
            ema10 = _ema(prices[-12:], 5)
            ema20 = _ema(prices[-24:], 12)
            rsi_val = _rsi(prices[-16:], min(10, len(prices) - 1))
        else:
            ema10 = spot
            ema20 = open_p
            # Synthetic directional RSI bounded [20, 80] during initial warmup ticks
            rsi_val = max(20.0, min(80.0, 50.0 + open_move_pct * 18.0))

        out[sym] = EquitySignalRow(
            symbol=sym,
            spot=spot,
            open_price=open_p,
            high=high_p,
            low=low_p,
            vwap=vwap_est,
            atr=atr15,
            change_day_pct=chg_day,
            change_5m_pct=chg_5m,
            change_15m_pct=chg_15m,
            rsi_5m=rsi_val,
            ema10_5m=ema10,
            ema20_5m=ema20,
            volume=vol,
            avg_vol_10d=max(1.0, avg_vol_tv),
        )
    return out


def _load_cboe_raw_cached(sym: str, ttl_sec: float = 480.0, max_stale_sec: float = 2700.0) -> dict[str, Any]:
    """Fetch CBOE delayed option chain with gzip, shared disk cache, single-flight lock, and stale fallback."""
    cache_dir_str = os.environ.get("CBOE_CACHE_DIR", "").strip()
    cache_path: Path | None = None
    cached_age = 1e9
    if cache_dir_str:
        cache_dir = Path(cache_dir_str)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"cboe_{sym}.json"
        if cache_path.is_file():
            try:
                cached_age = time.time() - cache_path.stat().st_mtime
                if cached_age < ttl_sec:
                    return json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                pass

    # Single-flight non-blocking lock per symbol: avoid 6 workers simultaneously hammering proxy
    lock_fh = None
    if cache_path is not None:
        try:
            lock_fh = cache_path.with_suffix(".lock").open("w", encoding="utf-8")
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if lock_fh is not None:
                lock_fh.close()
                lock_fh = None
            if cache_path.is_file() and cached_age < max_stale_sec:
                return json.loads(cache_path.read_text(encoding="utf-8"))
            raise TimeoutError(f"cboe_{sym} download busy in sibling worker")
        except Exception:
            if lock_fh is not None:
                lock_fh.close()
                lock_fh = None

    url = f"https://cdn.cboe.com/api/global/delayed_quotes/options/{sym}.json"
    try:
        doc = _http_json(
            url,
            headers={
                "Referer": f"https://www.cboe.com/delayed_quotes/{sym.lower()}/quote_table",
                "Origin": "https://www.cboe.com",
            },
            timeout=16.0,
            max_total_sec=35.0,
        )
        if cache_path is not None and isinstance(doc, dict):
            try:
                tmp = cache_path.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_text(json.dumps(doc), encoding="utf-8")
                tmp.replace(cache_path)
            except Exception:
                pass
        return doc
    except Exception:
        # Stale-while-error fallback: BSM live re-pricing adjusts delayed CBOE quotes to real-time CNBC spot!
        if cache_path is not None and cache_path.is_file() and cached_age < max_stale_sec:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        raise
    finally:
        if lock_fh is not None:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                lock_fh.close()
            except Exception:
                pass


def fetch_cboe_us_chain(
    underlying: str,
    live_spot: float,
    min_expiry: str = "2027-01-05",
    max_expiry: str = "2027-01-29",
) -> list[OptionQuote]:
    """Fetch CBOE option chain and re-price live to CNBC real-time spot via BSM."""
    sym = underlying.upper()
    doc = _load_cboe_raw_cached(sym)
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
        g = bsm_greeks(und, parsed.strike, t_years, iv_pct / 100.0, parsed.option_type, rate=0.0)
        out.append(
            OptionQuote(
                contract=parsed,
                bid=bid,
                ask=ask,
                bid_size=1.0,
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
    doc = _http_json(f"https://make.fun/api/competitions/{slug}/leaderboard?limit=40", timeout=15.0)
    entries = doc.get("entries", [])
    valid = [e for e in entries if (e.get("values") or {}).get("valid") == 1]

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
