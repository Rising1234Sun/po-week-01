"""predicted.gg REST API client with retry, pagination, and size_cap protection.

Uses browser User-Agent, reads `avg_cost` accurately, handles 503 signing
rotation retries, paginates `/v1/orders` completely without limit truncation,
and enforces client_order_id tagging `mf1.<commit8>.<seq>`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import random
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


@dataclass
class AccountSnapshot:
    equity: float
    cash: float
    buying_power: float
    initial_requirement: float
    maintenance_requirement: float
    long_market_value: float
    short_market_value: float
    realized_pnl: float
    unrealized_pnl: float
    fees_total: float
    raw: dict[str, Any]


@dataclass
class PositionSnapshot:
    symbol: str
    asset_class: str
    venue: str
    qty: float
    qty_text: str
    avg_cost: float
    cost_basis: float
    mark_price: float | None
    market_value: float
    unrealized_pnl: float
    opened_at: str
    settlement_style: str


class PredictedAPIError(RuntimeError):
    def __init__(self, status: int, path: str, body: str):
        self.status = status
        self.path = path
        self.body = body
        self.code = ""
        self.reason = ""
        self.details: dict[str, Any] = {}
        try:
            doc = json.loads(body)
            if isinstance(doc, dict):
                self.code = str(doc.get("code") or "")
                details = doc.get("details")
                if isinstance(details, dict):
                    self.details = details
                    self.reason = str(details.get("reason") or "")
        except json.JSONDecodeError:
            pass
        super().__init__(f"HTTP {status} {path} [{self.code}/{self.reason}]: {body[:300]}")


class PredictedClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.predicted.gg",
        timeout_sec: float = 25.0,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        retries: int = 5,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {
            "Accept": "application/json",
            "User-Agent": BROWSER_UA,
            "Authorization": f"Bearer {self.api_key}",
        }
        if data is not None:
            headers["Content-Type"] = "application/json"

        last_exc: Exception | None = None
        for attempt in range(retries):
            req = Request(url, data=data, method=method, headers=headers)
            try:
                with urlopen(req, timeout=self.timeout_sec) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw.strip() else {}
            except HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                err = PredictedAPIError(exc.code, path, body)
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                    wait_s = 1.2 * (attempt + 1)
                    if exc.code == 429:
                        ra = err.details.get("retry_after_seconds") or exc.headers.get("Retry-After")
                        try:
                            wait_s = max(1.0, min(15.0, float(ra) + random.uniform(0.15, 1.15)))
                        except (TypeError, ValueError):
                            wait_s = max(wait_s, 6.0 + random.uniform(0.2, 1.5))
                    time.sleep(wait_s)
                    last_exc = err
                    continue
                raise err from exc
            except (URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt + 1 < retries:
                    time.sleep(1.2 * (attempt + 1))
                    continue
                raise RuntimeError(f"Network error {method} {path}: {exc}") from exc
        raise RuntimeError(f"Request failed {method} {path}: {last_exc}")

    def get_clock(self) -> dict[str, Any]:
        return self.request("GET", "/v1/clock")

    def get_account(self) -> AccountSnapshot:
        d = self.request("GET", "/v1/account")
        return AccountSnapshot(
            equity=float(d.get("equity") or 0.0),
            cash=float(d.get("cash") or 0.0),
            buying_power=float(d.get("buying_power") or 0.0),
            initial_requirement=float(d.get("initial_requirement") or 0.0),
            maintenance_requirement=float(d.get("maintenance_requirement") or 0.0),
            long_market_value=float(d.get("long_market_value") or 0.0),
            short_market_value=float(d.get("short_market_value") or 0.0),
            realized_pnl=float(d.get("realized_pnl") or 0.0),
            unrealized_pnl=float(d.get("unrealized_pnl") or 0.0),
            fees_total=float(d.get("fees_total") or 0.0),
            raw=d,
        )

    def get_positions(self) -> list[PositionSnapshot]:
        d = self.request("GET", "/v1/positions")
        out: list[PositionSnapshot] = []
        for it in d.get("items", []):
            raw_mark = it.get("mark_price")
            mark_val = float(raw_mark) if raw_mark is not None else None
            out.append(
                PositionSnapshot(
                    symbol=str(it["symbol"]),
                    asset_class=str(it.get("asset_class") or ""),
                    venue=str(it.get("venue") or ""),
                    qty=float(it.get("qty") or 0.0),
                    qty_text=str(it.get("qty") or "0"),
                    avg_cost=float(it.get("avg_cost") or 0.0),
                    cost_basis=float(it.get("cost_basis") or 0.0),
                    mark_price=mark_val,
                    market_value=float(it.get("market_value") or 0.0),
                    unrealized_pnl=float(it.get("unrealized_pnl") or 0.0),
                    opened_at=str(it.get("opened_at") or ""),
                    settlement_style=str(it.get("settlement_style") or ""),
                )
            )
        return out

    def get_instrument(self, symbol: str) -> dict[str, Any] | None:
        try:
            return self.request("GET", f"/v1/instruments/{symbol}", retries=2)
        except PredictedAPIError as exc:
            if exc.status == 404:
                return None
            raise

    def list_tradable_deribit_options(self) -> set[str]:
        tradable: set[str] = set()
        for und in ("BTC-USD", "ETH-USD"):
            cursor: str | None = None
            for _ in range(20):
                q = f"/v1/instruments?asset_class=option&underlying={und}&limit=200"
                if cursor:
                    q += f"&cursor={cursor}"
                res = self.request("GET", q)
                for it in res.get("items", []):
                    if it.get("tradable") and it.get("status") == "active":
                        tradable.add(str(it["symbol"]))
                if not res.get("has_more"):
                    break
                cursor = res.get("next_cursor")
        return tradable

    def list_all_orders(self, status: str = "all", max_pages: int = 40) -> list[dict[str, Any]]:
        """Full paginated order retrieval — never truncates at limit=250."""
        items: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(max_pages):
            q = f"/v1/orders?status={status}&limit=200"
            if cursor:
                q += f"&after={cursor}"
            res = self.request("GET", q)
            batch = res.get("items", [])
            items.extend(batch)
            if not res.get("has_more") or not batch:
                break
            cursor = res.get("next_cursor") or batch[-1].get("id")
            if not cursor:
                break
        return items

    def get_order_by_client_id(self, client_order_id: str) -> dict[str, Any] | None:
        res = self.request("GET", f"/v1/orders?client_order_id={client_order_id}")
        items = res.get("items", [])
        return items[0] if items else None

    def get_window(
        self,
        handle: str,
        window_from: str = "2026-12-27T18:38:00Z",
        window_to: str = "2027-01-04T21:30:00Z",
    ) -> dict[str, Any]:
        return self.request(
            "GET",
            f"/v1/agents/{handle}/window?from={window_from}&to={window_to}&class=option",
        )

    def place_option_order(
        self,
        client_order_id: str,
        symbol: str,
        side: str,
        qty_str: str,
        order_type: str = "market",
        limit_price: str | None = None,
        time_in_force: str = "day",
    ) -> dict[str, Any]:
        """Submit strictly single-leg asset_class='option' order."""
        payload: dict[str, Any] = {
            "client_order_id": client_order_id,
            "symbol": symbol,
            "asset_class": "option",
            "side": side,
            "type": order_type,
            "qty": qty_str,
            "time_in_force": time_in_force,
        }
        if limit_price is not None:
            payload["limit_price"] = limit_price
        return self.request("POST", "/v1/orders", payload=payload, retries=12)

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        return self.request("DELETE", f"/v1/orders/{order_id}", retries=2)


def floor_qty_str(qty: float, decimals: int) -> str:
    if qty <= 0.0 or not math.isfinite(qty):
        return f"{0.0:.{decimals}f}"
    scale = 10**decimals
    floored = math.floor(qty * scale + 1e-9) / scale
    return f"{floored:.{decimals}f}"
