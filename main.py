"""Deterministic sandbox entrypoint for predicted-options-all-week-01.

Validates and copies PREDICTED.json from the repository root into the grader
output directory without any network access or environment secrets.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

# Ensure repository directory is importable under `python3 -P -s`.
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

MAX_BIND_BYTES = 16_384


def copy_bind_receipt(bot_dir: Path, output_dir: Path) -> int:
    src = bot_dir / "PREDICTED.json"
    dst = output_dir / "PREDICTED.json"
    if not src.is_file():
        print(f"Missing bind receipt: {src}", file=sys.stderr)
        return 1

    raw = src.read_bytes()
    if len(raw) == 0 or len(raw) > MAX_BIND_BYTES:
        print(f"Invalid PREDICTED.json size: {len(raw)} bytes", file=sys.stderr)
        return 1

    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"Invalid PREDICTED.json JSON: {exc}", file=sys.stderr)
        return 1

    if not isinstance(doc, dict) or not isinstance(doc.get("receipt"), dict):
        print("PREDICTED.json missing required receipt object", file=sys.stderr)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw)
    return 0


def main() -> int:
    bot_dir = Path(os.environ.get("MAKEFUN_BOT_DIR", "/bot"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    return copy_bind_receipt(bot_dir, output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
