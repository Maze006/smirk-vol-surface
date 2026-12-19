"""Option chains: MarketData.app, saved snapshots, and a synthetic demo."""
import datetime as dt
import gzip
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOTS = ROOT / "snapshots"
API = "https://api.marketdata.app/v1/options/chain/{}/"
TREASURY = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
            "daily-treasury-rates.csv/{y}/{ym}?type=daily_treasury_yield_curve"
            "&field_tdr_date_value_month={ym}&_format=csv")
TENORS = {"1 Mo": 1 / 12, "3 Mo": .25, "6 Mo": .5, "1 Yr": 1, "2 Yr": 2, "3 Yr": 3, "5 Yr": 5}
FLAT_RATE = 0.04


class DataError(RuntimeError):
    """A problem worth showing to the user as is."""


@dataclass
class Chain:
    symbol: str
    spot: float
    quote_time: dt.datetime          # timezone-aware UTC
    source: str
    quotes: pd.DataFrame             # expiry, T, strike, side, bid, ask, bid_size, ask_size,
    #                                  volume, open_interest, vendor_iv
    rates: dict = field(default_factory=dict)     # tenor in years -> continuous rate
    rates_note: str = ""

    def rate(self, T):
        t = sorted(self.rates)
        return np.interp(T, t, [self.rates[x] for x in t])


def read_token():
    """MARKETDATA_TOKEN from the environment, or from the project's .env file."""
    if os.environ.get("MARKETDATA_TOKEN"):
        return os.environ["MARKETDATA_TOKEN"].strip()
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "MARKETDATA_TOKEN" and value.strip():
                return value.strip().strip("\"'")
    return None


def fetch_chain(symbol, token=None, today=None):
    """Latest end-of-day chain the account may see.

    A date is always sent: dated requests cost 1 credit per 1,000 contracts, while
    undated ones can cost 1 credit per contract on paid plans.
    """
    symbol = symbol.strip().upper()
    if not symbol.replace(".", "").isalnum():
        raise DataError(f"'{symbol}' is not a valid ticker.")
    if not token and symbol != "AAPL":
        raise DataError(f"{symbol} needs a free MarketData.app token. Put it in the .env file as "
                        "MARKETDATA_TOKEN=... (only AAPL works without one).")
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    day = today or dt.datetime.now(dt.UTC).date()
    message = "no data returned"
    for _ in range(7):                       # step back over weekends, holidays and plan delay
        day -= dt.timedelta(days=1)
        if day.weekday() > 4:
            continue
        try:
            r = requests.get(API.format(symbol), headers=headers, timeout=60,
                             params={"date": day.isoformat(), "expiration": "all"})
        except requests.RequestException as e:
            raise DataError(f"Could not reach MarketData.app ({type(e).__name__}).") from e
        try:
            body = r.json()
        except ValueError:
            body = {}
        if r.ok and body.get("s") == "ok":
            return parse_marketdata(symbol, body)
        message = body.get("errmsg") or f"HTTP {r.status_code}"
        if r.status_code == 401:
            raise DataError(f"MarketData.app rejected the token: {message}")
        if r.status_code == 429:
            raise DataError("The daily MarketData.app credit limit is used up. Use a saved snapshot.")
    raise DataError(f"MarketData.app has no recent chain for {symbol}: {message}")


def parse_marketdata(symbol, j):
    q = pd.DataFrame({
        "expiry_ts": j["expiration"], "strike": j["strike"], "side": j["side"],
        "bid": j["bid"], "ask": j["ask"], "bid_size": j["bidSize"], "ask_size": j["askSize"],
        "volume": j["volume"], "open_interest": j["openInterest"], "vendor_iv": j["iv"],
        "updated": j["updated"]})
    now = int(q.updated.max())
    q = q[q.updated >= now - 3600]           # quotes from different times fake arbitrage
    q["T"] = (q.expiry_ts - now) / (365 * 86400)
    q["expiry"] = pd.to_datetime(q.expiry_ts, unit="s", utc=True).dt.strftime("%Y-%m-%d")
    q = q[q["T"] > 0]
    quote_time = dt.datetime.fromtimestamp(now, dt.UTC)
    rates, note = fetch_rates(quote_time.date())
    return Chain(symbol, float(np.median(j["underlyingPrice"])), quote_time, "MarketData.app end of day",
                 _clean(q), rates, note)


def _clean(q):
    q = q.drop(columns=["expiry_ts", "updated"], errors="ignore")
    num = [c for c in q.columns if c not in ("expiry", "side")]
    q[num] = q[num].apply(pd.to_numeric, errors="coerce").astype(float)
    q[["bid", "ask", "bid_size", "ask_size", "volume", "open_interest"]] = \
        q[["bid", "ask", "bid_size", "ask_size", "volume", "open_interest"]].fillna(0)
    return q.drop_duplicates(["expiry", "strike", "side"]).sort_values(
        ["T", "strike", "side"], ignore_index=True)


def fetch_rates(day):
    """US Treasury par yields on or before `day`, as continuous rates."""
    for month in (day, day.replace(day=1) - dt.timedelta(days=1)):
        try:
            r = requests.get(TREASURY.format(y=month.year, ym=month.strftime("%Y%m")), timeout=30)
            r.raise_for_status()
            t = pd.read_csv(io.StringIO(r.text))
            t["Date"] = pd.to_datetime(t["Date"], format="%m/%d/%Y")
            t = t[t.Date <= pd.Timestamp(day)].sort_values("Date")
            if len(t):
                row = t.iloc[-1]
                rates = {yrs: 2 * np.log1p(row[c] / 200) for c, yrs in TENORS.items()
                         if c in row and pd.notna(row[c])}
                return rates, f"US Treasury curve, {row.Date:%d %b %Y}"
        except (requests.RequestException, ValueError, KeyError):
            continue
    return {1.0: FLAT_RATE}, f"Treasury curve unavailable, using a flat {FLAT_RATE:.0%}"


def save_snapshot(c):
    SNAPSHOTS.mkdir(exist_ok=True)
    path = SNAPSHOTS / f"{c.symbol}_{c.quote_time:%Y-%m-%d}.json.gz"
    body = dict(symbol=c.symbol, spot=c.spot, quote_time=c.quote_time.isoformat(), source=c.source,
                rates=list(c.rates.items()), rates_note=c.rates_note,
                quotes=json.loads(c.quotes.to_json(orient="split", index=False, double_precision=12)))
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(body, f)
    return path


def load_snapshot(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        b = json.load(f)
    quotes = _clean(pd.DataFrame(b["quotes"]["data"], columns=b["quotes"]["columns"]))
    return Chain(b["symbol"], b["spot"], dt.datetime.fromisoformat(b["quote_time"]), b["source"],
                 quotes, {float(k): v for k, v in b["rates"]}, b["rates_note"])


def list_snapshots():
    """Most recently fetched first."""
    return sorted(SNAPSHOTS.glob("*.json.gz"), key=lambda p: p.stat().st_mtime, reverse=True)


def synthetic_chain(planted=True, seed=0, spot=600.0, r=0.04, q=0.012):
    """American quotes priced off a known arbitrage-free surface.

    With `planted`, four quotes are corrupted so each kind of flag has something to find.
    """
    from .pricing import american_price
    rng = np.random.default_rng(seed)
    now = dt.datetime(2026, 1, 5, 21, tzinfo=dt.UTC)
    frames = []
    for days in (11, 25, 46, 74, 102, 165, 256, 347, 529):
        T = days / 365
        F = spot * np.exp((r - q) * T)
        width = 2.6 * 0.2 * np.sqrt(T)
        step = 5.0 if T < 0.5 else 10.0
        K = np.arange(np.ceil(spot * np.exp(-1.5 * width) / step) * step, spot * np.exp(width), step)
        vol = synthetic_vol(np.log(K / F), T)
        for side, cp in (("call", 1), ("put", -1)):
            fair = american_price(spot, K, T, r, q, vol, cp)
            half = np.maximum(0.01, 0.006 * fair)
            mid = fair + rng.uniform(-0.3, 0.3, len(K)) * half
            frames.append(pd.DataFrame(dict(
                expiry=f"{now + dt.timedelta(days=days):%Y-%m-%d}", T=T, strike=K, side=side,
                bid=np.maximum(np.floor((mid - half) * 100) / 100, 0),
                ask=np.ceil((mid + half) * 100) / 100,
                bid_size=20, ask_size=20, volume=100, open_interest=1000, vendor_iv=vol)))
    d = pd.concat(frames, ignore_index=True)
    if planted:
        exp = sorted(d.expiry.unique())

        def bump(e, strike, side, amount):
            row = (d.expiry == exp[e]) & (d.strike == strike) & (d.side == side)
            assert row.sum() == 1
            d.loc[row, ["bid", "ask"]] += amount
        bump(2, 600, "call", 4.0)       # butterfly
        bump(3, 540, "put", 5.0)        # vertical and butterfly
        bump(5, 640, "call", -1.2)      # cheap
        bump(6, 600, "put", -14.0)      # calendar
    return Chain("DEMO", spot, now, "Synthetic demo", _clean(d), {1.0: r}, f"flat {r:.0%}")


def synthetic_vol(k, T):
    """SSVI surface with power-law phi; satisfies the Gatheral-Jacquier no-arbitrage conditions."""
    theta, rho = 0.04 * T, -0.6
    phi = 0.8 / (theta ** 0.45 * (1 + theta) ** 0.55)
    return np.sqrt(theta / 2 * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho ** 2)) / T)
