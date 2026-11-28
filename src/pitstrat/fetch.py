"""Download race data from the OpenF1 REST API into a local JSON cache.

Every response is cached under data/raw/<endpoint>/<session_key>.json, so a
race is downloaded once and everything downstream runs offline.

    python -m pitstrat.fetch --years 2023 2024 2025 2026
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests

API = "https://api.openf1.org/v1"
RAW = Path(__file__).resolve().parents[2] / "data" / "raw"

# Per-race endpoints. Gaps between cars come from lap line-crossing times,
# so the large, slow /intervals feed is not needed.
SESSION_ENDPOINTS = [
    "drivers",
    "laps",
    "pit",
    "stints",
    "weather",
    "race_control",
    "session_result",
]

MIN_GAP_S = 0.5  # stay at or under ~2 requests/s
_last_request = 0.0


def _get(endpoint: str, params: dict) -> list[dict]:
    global _last_request
    for attempt in range(6):
        wait = MIN_GAP_S - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()
        r = requests.get(f"{API}/{endpoint}", params=params, timeout=60)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2**attempt)
            continue
        if r.status_code == 404:
            # OpenF1 answers 404 with {"detail": "No results found."}
            return []
        r.raise_for_status()
        return r.json()
    r.raise_for_status()
    return []


def cached(endpoint: str, key: str, params: dict, refresh: bool = False) -> list[dict]:
    path = RAW / endpoint / f"{key}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))
    rows = _get(endpoint, params)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def race_sessions(year: int, refresh: bool = False) -> list[dict]:
    return cached(
        "sessions",
        f"races_{year}",
        {"year": year, "session_name": "Race"},
        refresh=refresh,
    )


def fetch_session(session_key: int) -> dict[str, int]:
    counts = {}
    for ep in SESSION_ENDPOINTS:
        rows = cached(ep, str(session_key), {"session_key": session_key})
        counts[ep] = len(rows)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2023, 2024, 2025, 2026])
    ap.add_argument(
        "--refresh-calendar",
        action="store_true",
        help="re-download the session lists (pick up races run since the last fetch)",
    )
    args = ap.parse_args()

    now = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
    for year in args.years:
        sessions = race_sessions(year, refresh=args.refresh_calendar)
        for s in sessions:
            if s["date_end"][:19] > now:
                continue  # not run yet
            counts = fetch_session(s["session_key"])
            print(
                f"{year} {s['circuit_short_name']:<18} {s['session_key']:>6} "
                + " ".join(f"{k}={v}" for k, v in counts.items()),
                flush=True,
            )


if __name__ == "__main__":
    main()
