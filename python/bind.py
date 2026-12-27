"""Deterministic bind-by-receipt helper for predicted-options-all-week-01.

Computes the competition's mf1:<40-char base32> nonce, submits one resting
far-below-touch BTC-USD limit buy ($1, qty 0.0001, gtc) that never fills,
and writes PREDICTED.json at the target path.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def compute_bind_nonce(slug: str, account_id: str, agent_id: str) -> str:
    preimage = f"makefun predicted bind v1\n{slug}\n{account_id}\n{agent_id}".encode("utf-8")
    digest = hashlib.sha256(preimage).digest()
    encoded = base64.b32encode(digest).decode("ascii").rstrip("=").lower()
    return f"mf1:{encoded[:40]}"


def post_bind_order(base_url: str, api_key: str, payload: dict[str, Any]) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/v1/orders"
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": BROWSER_UA,
            "Authorization": f"Bearer {api_key}",
        },
    )
    try:
        with urlopen(req, timeout=25) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} /v1/orders: {body[:350]}") from exc


def main() -> int:
    base_url = os.environ.get("PREDICTED_API_URL", "https://api.predicted.gg").strip()
    api_key = os.environ["CT_API_KEY"].strip()
    account_id = os.environ["MAKEFUN_ACCOUNT_ID"].strip()
    agent_id = os.environ["PREDICTED_AGENT_ID"].strip()
    handle = os.environ["PREDICTED_AGENT_HANDLE"].strip()
    slug = os.environ.get("COMPETITION_SLUG", "predicted-options-all-week-01").strip()
    out_path = Path(os.environ.get("PREDICTED_OUT", "../PREDICTED.json")).resolve()

    nonce = compute_bind_nonce(slug, account_id, agent_id)
    order_req = {
        "client_order_id": nonce,
        "symbol": "BTC-USD",
        "asset_class": "crypto",
        "side": "buy",
        "type": "limit",
        "qty": "0.0001",
        "limit_price": "1",
        "time_in_force": "gtc",
    }
    accepted = post_bind_order(base_url, api_key, order_req)
    order = accepted.get("order")
    receipt = accepted.get("receipt")
    if not isinstance(order, dict) or not isinstance(receipt, dict):
        raise RuntimeError("Invalid /v1/orders bind response")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"handle": handle, "order": order, "receipt": receipt}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Bound @{handle} -> {out_path.name} ({nonce}, order_id={receipt.get('order_id')})")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
