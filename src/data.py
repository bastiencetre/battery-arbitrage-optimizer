"""Day-ahead prices from the Energy-Charts API (Fraunhofer ISE, CC BY 4.0), cached locally."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

API = "https://api.energy-charts.info"
CACHE = Path(__file__).resolve().parent.parent / "data"
BZN = {"DE": "DE-LU", "FR": "FR"}


def _get(url: str, retries: int = 6) -> dict:
    raw = CACHE / "raw" / (url.split("/")[-1].replace("?", "_").replace("&", "_").replace("=", "-") + ".json")
    if raw.exists():
        return json.loads(raw.read_text())
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "battery-arbitrage-optimizer/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read()
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.write_bytes(body)
            time.sleep(1.5)
            return json.loads(body)
        except urllib.error.HTTPError as e:
            if attempt == retries - 1:
                raise
            time.sleep(30 * (attempt + 1) if e.code == 429 else 3)
    raise RuntimeError("unreachable")


def hourly_prices(zone: str, start_year: int = 2019, end: str | None = None) -> pd.Series:
    """Hourly day-ahead price in EUR/MWh (15-minute prices since Oct. 2025 are averaged to the hour)."""
    end = end or pd.Timestamp.today().strftime("%Y-%m-01")
    parts = []
    for y in range(start_year, int(end[:4]) + 1):
        a, b = f"{y}-01-01", min(f"{y + 1}-01-01", end)
        if a >= b:
            continue
        j = _get(f"{API}/price?bzn={BZN[zone]}&start={a}&end={b}")
        idx = pd.to_datetime(j["unix_seconds"], unit="s", utc=True).tz_convert("Europe/Berlin")
        parts.append(pd.Series(j["price"], index=idx))
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated()]
    s = s[s.index < pd.Timestamp(end, tz="Europe/Berlin")].resample("h").mean()
    return s.rename("price")
