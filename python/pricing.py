"""Black-Scholes-Merton pricing, Greeks, contract parsing, fees, and MPPM scoring.

Pure Python 3.13 standard library implementation for both US listed OPRA
options (OCC format, multiplier 100) and Deribit USDC-settled crypto options
(multiplier 1, European cash-settled at 08:00 UTC).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
import re

OCC_RE = re.compile(r"^([A-Z]{1,6})(\d{2})(\d{2})(\d{2})([CP])(\d{8})$")
DERIBIT_RE = re.compile(r"^(BTC|ETH)_USDC-(\d{1,2})([A-Z]{3})(\d{2})-(\d+(?:\.\d+)?)-([CP])$")

MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

SQRT_2PI = math.sqrt(2.0 * math.pi)
SQRT_2 = math.sqrt(2.0)


@dataclass(frozen=True)
class ParsedContract:
    symbol: str
    venue: str           # "ALPACA_OPRA" | "DERIBIT"
    underlying: str      # e.g. "SPY" or "BTC-USD"
    expiry_date: str     # "YYYY-MM-DD"
    expiry_utc: datetime
    strike: float
    option_type: str     # "call" | "put"
    multiplier: int      # 100 for US OPRA, 1 for Deribit
    qty_decimals: int    # 0 for US, 2 for BTC, 1 for ETH
    min_qty: float       # 1.0 for US, 0.01 for BTC, 0.1 for ETH


@dataclass(frozen=True)
class Greeks:
    price: float
    delta: float
    gamma: float
    vega: float          # per 1.00 (100% vol) change
    theta_per_day: float # USD per calendar day


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / SQRT_2))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / SQRT_2PI


def parse_contract(symbol: str) -> ParsedContract | None:
    sym = symbol.strip().upper()
    m = OCC_RE.fullmatch(sym)
    if m:
        und, yy, mm, dd, cp, strike_raw = m.groups()
        year = 2000 + int(yy)
        month = int(mm)
        day = int(dd)
        # US listed options expire at 16:00 ET (21:00 UTC in EST winter).
        exp_utc = datetime(year, month, day, 21, 0, 0, tzinfo=timezone.utc)
        return ParsedContract(
            symbol=sym,
            venue="ALPACA_OPRA",
            underlying=und,
            expiry_date=f"{year:04d}-{month:02d}-{day:02d}",
            expiry_utc=exp_utc,
            strike=int(strike_raw) / 1000.0,
            option_type="call" if cp == "C" else "put",
            multiplier=100,
            qty_decimals=0,
            min_qty=1.0,
        )

    m = DERIBIT_RE.fullmatch(sym)
    if m:
        coin, dd_str, mon_str, yy_str, strike_str, cp = m.groups()
        month = MONTH_MAP.get(mon_str)
        if month is None:
            return None
        year = 2000 + int(yy_str)
        day = int(dd_str)
        # Deribit options cash-settle at 08:00 UTC.
        exp_utc = datetime(year, month, day, 8, 0, 0, tzinfo=timezone.utc)
        return ParsedContract(
            symbol=sym,
            venue="DERIBIT",
            underlying=f"{coin}-USD",
            expiry_date=f"{year:04d}-{month:02d}-{day:02d}",
            expiry_utc=exp_utc,
            strike=float(strike_str),
            option_type="call" if cp == "C" else "put",
            multiplier=1,
            qty_decimals=2 if coin == "BTC" else 1,
            min_qty=0.01 if coin == "BTC" else 0.1,
        )
    return None


def bsm_greeks(
    spot: float,
    strike: float,
    t_years: float,
    vol: float,
    option_type: str,
    rate: float = 0.042,
) -> Greeks:
    """Compute Black-Scholes-Merton price and Greeks."""
    if spot <= 0.0 or strike <= 0.0:
        return Greeks(0.0, 0.0, 0.0, 0.0, 0.0)
    is_call = option_type.lower() == "call"
    if t_years <= 1e-8 or vol <= 1e-8:
        intrinsic = max(0.0, spot - strike) if is_call else max(0.0, strike - spot)
        delta = (1.0 if spot > strike else 0.0) if is_call else (-1.0 if spot < strike else 0.0)
        return Greeks(intrinsic, delta, 0.0, 0.0, 0.0)

    sqrt_t = math.sqrt(t_years)
    vol_sqrt_t = vol * sqrt_t
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * t_years) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    disc = math.exp(-rate * t_years)
    pdf_d1 = norm_pdf(d1)

    if is_call:
        price = spot * norm_cdf(d1) - strike * disc * norm_cdf(d2)
        delta = norm_cdf(d1)
        theta_yr = -(spot * pdf_d1 * vol) / (2.0 * sqrt_t) - rate * strike * disc * norm_cdf(d2)
    else:
        price = strike * disc * norm_cdf(-d2) - spot * norm_cdf(-d1)
        delta = norm_cdf(d1) - 1.0
        theta_yr = -(spot * pdf_d1 * vol) / (2.0 * sqrt_t) + rate * strike * disc * norm_cdf(-d2)

    gamma = pdf_d1 / (spot * vol_sqrt_t)
    vega = spot * pdf_d1 * sqrt_t
    return Greeks(
        price=max(0.0, price),
        delta=delta,
        gamma=gamma,
        vega=vega,
        theta_per_day=theta_yr / 365.0,
    )


def reprice_us_option_live(
    cboe_bid: float,
    cboe_ask: float,
    cboe_spot: float,
    live_spot: float,
    strike: float,
    expiry_utc: datetime,
    iv: float,
    option_type: str,
    now_utc: datetime | None = None,
    rate: float = 0.042,
) -> tuple[float, float, Greeks]:
    """Adjust CBOE 15m-delayed bid/ask to live spot using BSM differential.

    Preserves the observed market spread while shifting mid by the exact BSM
    price change between `cboe_spot` and `live_spot`.
    """
    now = now_utc or datetime.now(timezone.utc)
    t_years = max(1e-6, (expiry_utc - now).total_seconds() / (365.0 * 86400.0))
    sigma = max(0.05, min(3.0, iv if iv > 0.0 else 0.25))
    g_live = bsm_greeks(live_spot, strike, t_years, sigma, option_type, rate=rate)
    if cboe_spot <= 0.0 or live_spot <= 0.0 or abs(live_spot - cboe_spot) / cboe_spot < 1e-5:
        return cboe_bid, cboe_ask, g_live

    g_ref = bsm_greeks(cboe_spot, strike, t_years, sigma, option_type, rate=rate)
    shift = g_live.price - g_ref.price
    half_spread = max(0.01, (cboe_ask - cboe_bid) * 0.5)
    new_mid = max(0.02, (cboe_bid + cboe_ask) * 0.5 + shift)
    new_bid = max(0.01, round(new_mid - half_spread, 2))
    new_ask = max(new_bid + 0.01, round(new_mid + half_spread, 2))
    return new_bid, new_ask, g_live


def estimate_option_fee_usd(
    venue: str,
    qty: float,
    option_price: float,
    underlying_price: float,
    side: str = "buy",
) -> float:
    """Estimate venue fees matching predicted.gg's published fee schedules."""
    qty = abs(qty)
    if qty <= 0.0:
        return 0.0
    if venue == "DERIBIT":
        # 0.03% of underlying coin value, capped at 12.5% of option premium.
        per_coin = min(0.0003 * underlying_price, 0.125 * option_price)
        return qty * per_coin
    # US OPRA: $0.65/contract ($1.00 min) + ~$0.075 OCC/ORF/CAT + small TAF/SEC on sells.
    commission = max(1.00, 0.65 * qty)
    reg = 0.075 * qty
    if side.lower() == "sell":
        notional = qty * option_price * 100.0
        reg += 0.00279 * qty + 0.0000278 * notional
    return commission + reg


def estimate_roundtrip_friction_pct(
    venue: str,
    bid: float,
    ask: float,
    qty: float,
    underlying_price: float,
) -> float:
    """Total round-trip cost (spread + buy fee + sell fee) as fraction of mid notional."""
    if bid <= 0.0 or ask <= bid or qty <= 0.0:
        return 1.0
    mid = 0.5 * (bid + ask)
    mult = 100.0 if venue == "ALPACA_OPRA" else 1.0
    notional = qty * mid * mult
    if notional <= 0.0:
        return 1.0
    spread_cost = (ask - bid) * qty * mult
    buy_fee = estimate_option_fee_usd(venue, qty, ask, underlying_price, "buy")
    sell_fee = estimate_option_fee_usd(venue, qty, bid, underlying_price, "sell")
    return (spread_cost + buy_fee + sell_fee) / notional


def compute_mppm(
    split_returns: list[float],
    rf_per_split: float = 0.0,
    gamma: float = 10.0,
    periods_per_year: float = 252.0,
) -> float:
    """Compute exact annualized MPPM(gamma) matching make.fun L1 scorer."""
    if not split_returns:
        return 0.0
    if any(1.0 + r <= 0.0 for r in split_returns):
        return -100.0
    t_count = len(split_returns)
    total = 0.0
    for r in split_returns:
        gross = (1.0 + r) / (1.0 + rf_per_split)
        total += gross ** (1.0 - gamma)
    val = (periods_per_year / (1.0 - gamma)) * math.log(total / t_count)
    return max(-100.0, val)
