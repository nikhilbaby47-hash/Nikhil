#!/usr/bin/env python3
"""
crypto_report.py — Live crypto intelligence report (free data, zero dependencies).

What it does
------------
Pulls REAL, live data from free public APIs and prints a structured report for a
fixed portfolio (BTC, SOL, ETH, RENDER, HYPE, ONDO). Every number is fetched or
computed from candles — nothing is invented.

Data sources (all free, no API key):
  - CoinGecko   : prices, 24h/7d/30d change, market cap, global dominance, sectors
  - alternative.me : Crypto Fear & Greed Index
  - OKX (public): daily candles for technicals + perpetual funding & open interest

Report sections:
  [1] Market pulse (Fear & Greed, total cap, dominance)
  [2] Portfolio price snapshot (+ change since last saved run)
  [3] Technicals per asset (RSI, MACD, 50/200 MA — computed from candles)
  [4] Derivatives (funding + open interest)
  [5] Sector rotation (AI / RWA / DePIN / L2 / L1 / DeFi / Gaming / Meme)

History:
  Each run is saved to SQLite (queryable tables) and appended to a tidy CSV,
  so you can track how prices, indicators, and sector caps move over time.
  Subsequent runs show deltas ("since last run") automatically.

What it deliberately does NOT do
--------------------------------
  - It does not output buy/sell calls, entry/exit prices, stop-losses, or how to
    allocate your money. Those are individualized financial decisions. The script
    gives you the measured market state; the decision is yours.

Usage
-----
    python3 crypto_report.py                 # full report (saves history)
    python3 crypto_report.py --json          # also dump machine-readable JSON
    python3 crypto_report.py --no-funding    # skip OKX funding/OI calls (faster)
    python3 crypto_report.py --no-save       # don't write history
    python3 crypto_report.py --db my.db --csv my.csv   # custom history paths

Requires only Python 3.8+ (standard library).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

# --------------------------------------------------------------------------- #
# Portfolio configuration
# --------------------------------------------------------------------------- #
# coingecko_id -> id used by CoinGecko API (spot price, market cap, dominance, ATH)
# okx_inst     -> OKX USDT perpetual instId (daily candles + funding + open interest)
PORTFOLIO = [
    {"name": "Bitcoin",     "ticker": "BTC",    "coingecko_id": "bitcoin",      "okx_inst": "BTC-USDT-SWAP"},
    {"name": "Ethereum",    "ticker": "ETH",    "coingecko_id": "ethereum",     "okx_inst": "ETH-USDT-SWAP"},
    {"name": "Solana",      "ticker": "SOL",    "coingecko_id": "solana",       "okx_inst": "SOL-USDT-SWAP"},
    {"name": "Render",      "ticker": "RENDER", "coingecko_id": "render-token", "okx_inst": "RENDER-USDT-SWAP"},
    {"name": "Hyperliquid", "ticker": "HYPE",   "coingecko_id": "hyperliquid",  "okx_inst": "HYPE-USDT-SWAP"},
    {"name": "Ondo",        "ticker": "ONDO",   "coingecko_id": "ondo-finance", "okx_inst": "ONDO-USDT-SWAP"},
]

CG_BASE = "https://api.coingecko.com/api/v3"
FNG_URL = "https://api.alternative.me/fng/?limit=2"
OKX_BASE = "https://www.okx.com/api/v5"

# Sector categories to track for rotation (CoinGecko category id -> short label)
TRACKED_CATEGORIES = {
    "artificial-intelligence": "AI",
    "real-world-assets-rwa": "RWA",
    "depin": "DePIN",
    "layer-2": "L2",
    "layer-1": "L1",
    "decentralized-finance-defi": "DeFi",
    "gaming": "Gaming",
    "meme-token": "Meme",
}

DB_PATH_DEFAULT = "crypto_history.db"
CSV_PATH_DEFAULT = "crypto_history.csv"

USER_AGENT = "crypto-report/1.0 (+https://example.local)"


# --------------------------------------------------------------------------- #
# HTTP helper
# --------------------------------------------------------------------------- #
def http_get_json(url: str, retries: int = 4, backoff: float = 3.0):
    """GET a URL and parse JSON. Returns (data, None) or (None, error_str).

    Retries on rate-limit / transient errors with linear backoff.
    """
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8")), None
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}"
            # 429 = rate limited; 5xx = transient. Wait progressively longer and retry.
            if e.code in (429, 418, 500, 502, 503, 504):
                time.sleep(backoff * (attempt + 1))
                continue
            return None, last_err
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            last_err = str(e)
            time.sleep(backoff * (attempt + 1))
    return None, last_err


# --------------------------------------------------------------------------- #
# Indicator math (pure Python, no numpy)
# --------------------------------------------------------------------------- #
def sma(values, period):
    if len(values) < period:
        return None
    return sum(values[-period:]) / period


def ema_series(values, period):
    """Return the full EMA series for `values`."""
    if len(values) < period:
        return []
    k = 2 / (period + 1)
    # seed with SMA of first `period`
    ema = sum(values[:period]) / period
    out = [ema]
    for price in values[period:]:
        ema = price * k + ema * (1 - k)
        out.append(ema)
    return out


def rsi(closes, period=14):
    """Wilder's RSI on the most recent point."""
    if len(closes) < period + 1:
        return None
    gains, losses = [], []
    for i in range(1, len(closes)):
        delta = closes[i] - closes[i - 1]
        gains.append(max(delta, 0.0))
        losses.append(max(-delta, 0.0))
    # initial average
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    # Wilder smoothing across the rest
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def macd(closes, fast=12, slow=26, signal=9):
    """Return (macd_line, signal_line, histogram) for the latest point."""
    if len(closes) < slow + signal:
        return None
    ema_fast = ema_series(closes, fast)
    ema_slow = ema_series(closes, slow)
    # align: ema_fast is longer; trim to match ema_slow length
    diff = len(ema_fast) - len(ema_slow)
    ema_fast = ema_fast[diff:]
    macd_line_series = [f - s for f, s in zip(ema_fast, ema_slow)]
    signal_series = ema_series(macd_line_series, signal)
    if not signal_series:
        return None
    macd_line = macd_line_series[-1]
    signal_line = signal_series[-1]
    return macd_line, signal_line, macd_line - signal_line


# --------------------------------------------------------------------------- #
# Fetchers
# --------------------------------------------------------------------------- #
def fetch_fear_greed():
    data, err = http_get_json(FNG_URL)
    if err or not data or "data" not in data:
        return {"error": err or "no data"}
    today = data["data"][0]
    yday = data["data"][1] if len(data["data"]) > 1 else None
    return {
        "value": int(today["value"]),
        "label": today["value_classification"],
        "yesterday": int(yday["value"]) if yday else None,
        "timestamp": int(today["timestamp"]),
    }


def fetch_global():
    data, err = http_get_json(f"{CG_BASE}/global")
    if err or not data:
        return {"error": err or "no data"}
    d = data["data"]
    return {
        "total_mcap_usd": d["total_market_cap"]["usd"],
        "total_vol_usd": d["total_volume"]["usd"],
        "btc_dominance": d["market_cap_percentage"].get("btc"),
        "eth_dominance": d["market_cap_percentage"].get("eth"),
        "mcap_change_24h": d["market_cap_change_percentage_24h_usd"],
        "active_cryptos": d.get("active_cryptocurrencies"),
    }


def fetch_markets(ids):
    joined = ",".join(ids)
    url = (
        f"{CG_BASE}/coins/markets?vs_currency=usd&ids={joined}"
        "&price_change_percentage=24h,7d,30d&sparkline=false"
    )
    data, err = http_get_json(url)
    if err or not data:
        return {}, err
    out = {}
    for row in data:
        out[row["id"]] = row
    return out, None


def fetch_okx_daily_closes(inst, limit=300):
    """Daily closing prices from OKX perpetual candles, oldest -> newest."""
    url = f"{OKX_BASE}/market/candles?instId={inst}&bar=1D&limit={limit}"
    data, err = http_get_json(url)
    if err or not data or data.get("code") != "0" or not data.get("data"):
        return None
    # OKX returns newest-first rows: [ts, o, h, l, c, vol, ...]
    rows = list(reversed(data["data"]))
    try:
        return [float(r[4]) for r in rows]
    except (ValueError, IndexError):
        return None


def fetch_cg_daily_closes(coingecko_id, days=365):
    """Fallback: daily closing prices from CoinGecko market chart."""
    url = f"{CG_BASE}/coins/{coingecko_id}/market_chart?vs_currency=usd&days={days}"
    data, err = http_get_json(url)
    if err or not data or "prices" not in data:
        return None
    return [p[1] for p in data["prices"]]


def fetch_daily_closes(coin):
    """Prefer OKX candles (reliable, no rate limit); fall back to CoinGecko."""
    closes = fetch_okx_daily_closes(coin["okx_inst"]) if coin.get("okx_inst") else None
    if closes and len(closes) >= 60:
        return closes, "OKX 1D candles"
    cg = fetch_cg_daily_closes(coin["coingecko_id"])
    if cg and len(cg) >= 60:
        return cg, "CoinGecko daily"
    return (closes or cg), "partial"


def fetch_funding(inst):
    """OKX perpetual funding rate (per funding interval, ~8h) + open interest."""
    result = {}
    fr, err = http_get_json(f"{OKX_BASE}/public/funding-rate?instId={inst}")
    if not err and fr and fr.get("data"):
        d = fr["data"][0]
        result["funding_rate_pct"] = float(d["fundingRate"]) * 100
        if d.get("nextFundingRate") not in (None, ""):
            result["next_funding_rate_pct"] = float(d["nextFundingRate"]) * 100
    oi, err2 = http_get_json(f"{OKX_BASE}/public/open-interest?instId={inst}")
    if not err2 and oi and oi.get("data"):
        d = oi["data"][0]
        # oiCcy = open interest expressed in the base coin
        result["open_interest_coin"] = float(d.get("oiCcy", 0) or 0)
    return result or {"error": "unavailable"}


def fetch_categories():
    """CoinGecko category market caps + 24h change for tracked sectors."""
    data, err = http_get_json(f"{CG_BASE}/coins/categories")
    if err or not data:
        return {}, err
    out = {}
    for c in data:
        cid = c.get("id")
        if cid in TRACKED_CATEGORIES:
            out[cid] = {
                "label": TRACKED_CATEGORIES[cid],
                "name": c.get("name"),
                "market_cap": c.get("market_cap"),
                "change_24h": c.get("market_cap_change_24h"),
                "volume_24h": c.get("volume_24h"),
                "top_3": c.get("top_3_coins_id") or [],
            }
    return out, None


# --------------------------------------------------------------------------- #
# Analysis (descriptive, not prescriptive)
# --------------------------------------------------------------------------- #
def classify_rsi(value):
    if value is None:
        return "n/a"
    if value >= 70:
        return "overbought (>70)"
    if value <= 30:
        return "oversold (<30)"
    if value >= 55:
        return "bullish lean"
    if value <= 45:
        return "bearish lean"
    return "neutral"


def analyze_asset(closes):
    """Compute indicators and a descriptive (non-advisory) read."""
    if not closes or len(closes) < 60:
        return {"error": "insufficient history for technicals"}
    price = closes[-1]
    ma50 = sma(closes, 50)
    ma200 = sma(closes, 200)
    rsi_d = rsi(closes, 14)
    macd_vals = macd(closes)

    read = {}
    read["price"] = price
    read["ma50"] = ma50
    read["ma200"] = ma200
    read["rsi14"] = rsi_d
    read["rsi_zone"] = classify_rsi(rsi_d)

    if macd_vals:
        m, s, h = macd_vals
        read["macd"] = m
        read["macd_signal"] = s
        read["macd_hist"] = h
        read["macd_state"] = "bullish (line > signal)" if h > 0 else "bearish (line < signal)"

    # MA structure
    if ma50 and ma200:
        read["ma_cross"] = "golden cross (50>200)" if ma50 > ma200 else "death cross (50<200)"
        if price > ma50 > ma200:
            read["trend"] = "uptrend (price>50MA>200MA)"
        elif price < ma50 < ma200:
            read["trend"] = "downtrend (price<50MA<200MA)"
        else:
            read["trend"] = "mixed / transitional"
    elif ma50:
        read["trend"] = "above 50MA" if price > ma50 else "below 50MA"
        read["ma_cross"] = "n/a (need 200d history)"

    return read


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def fmt_usd(v):
    if v is None:
        return "n/a"
    if abs(v) >= 1e12:
        return f"${v/1e12:,.2f}T"
    if abs(v) >= 1e9:
        return f"${v/1e9:,.2f}B"
    if abs(v) >= 1e6:
        return f"${v/1e6:,.2f}M"
    if abs(v) >= 1:
        return f"${v:,.2f}"
    return f"${v:,.6f}"


def fmt_pct(v):
    if v is None:
        return "n/a"
    sign = "+" if v >= 0 else ""
    return f"{sign}{v:.2f}%"


def hr(char="-", n=74):
    return char * n


# --------------------------------------------------------------------------- #
# History persistence (SQLite + tidy CSV) and run-over-run deltas
# --------------------------------------------------------------------------- #
def init_db(path):
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute("""CREATE TABLE IF NOT EXISTS runs(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts_utc TEXT, fng INTEGER, total_mcap REAL,
        btc_dom REAL, eth_dom REAL, raw_json TEXT)""")
    cur.execute("""CREATE TABLE IF NOT EXISTS asset_history(
        run_id INTEGER, ts_utc TEXT, ticker TEXT, price REAL,
        pct_24h REAL, pct_7d REAL, rsi14 REAL, trend TEXT,
        macd_state TEXT, funding_pct REAL, oi_usd REAL)""")
    cur.execute("""CREATE TABLE IF NOT EXISTS category_history(
        run_id INTEGER, ts_utc TEXT, category TEXT, label TEXT,
        market_cap REAL, change_24h REAL)""")
    conn.commit()
    return conn


def load_latest_run(path):
    """Return the most recent previously saved report dict, or None."""
    if not path or not os.path.exists(path):
        return None
    try:
        conn = sqlite3.connect(path)
        cur = conn.cursor()
        cur.execute("SELECT raw_json FROM runs ORDER BY id DESC LIMIT 1")
        row = cur.fetchone()
        conn.close()
        if row and row[0]:
            return json.loads(row[0])
    except (sqlite3.Error, json.JSONDecodeError):
        return None
    return None


def save_snapshot(db_path, csv_path, report):
    """Persist a run to SQLite and append tidy rows to CSV. Returns row count info."""
    g = report.get("global", {}) or {}
    fng = report.get("fear_greed", {}) or {}

    conn = init_db(db_path)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO runs(ts_utc,fng,total_mcap,btc_dom,eth_dom,raw_json) VALUES(?,?,?,?,?,?)",
        (report["generated_utc"], fng.get("value"), g.get("total_mcap_usd"),
         g.get("btc_dominance"), g.get("eth_dominance"), json.dumps(report, default=str)),
    )
    run_id = cur.lastrowid
    ts = report["generated_utc"]

    for ticker, a in report.get("assets", {}).items():
        m = a.get("market", {}) or {}
        t = a.get("technicals", {}) or {}
        d = a.get("derivatives", {}) or {}
        oi_usd = None
        if d.get("open_interest_coin") and m.get("price"):
            oi_usd = d["open_interest_coin"] * m["price"]
        cur.execute(
            """INSERT INTO asset_history(run_id,ts_utc,ticker,price,pct_24h,pct_7d,
               rsi14,trend,macd_state,funding_pct,oi_usd) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (run_id, ts, ticker, m.get("price"), m.get("pct_24h"), m.get("pct_7d"),
             t.get("rsi14"), t.get("trend"), t.get("macd_state"),
             d.get("funding_rate_pct"), oi_usd),
        )

    for cid, c in report.get("categories", {}).items():
        cur.execute(
            """INSERT INTO category_history(run_id,ts_utc,category,label,market_cap,change_24h)
               VALUES(?,?,?,?,?,?)""",
            (run_id, ts, cid, c.get("label"), c.get("market_cap"), c.get("change_24h")),
        )
    conn.commit()
    conn.close()

    _append_csv(csv_path, report)
    return run_id


def _append_csv(csv_path, report):
    """Append the run as tidy long-format rows: ts_utc, scope, name, metric, value."""
    new_file = not os.path.exists(csv_path)
    rows = []
    ts = report["generated_utc"]
    g = report.get("global", {}) or {}
    fng = report.get("fear_greed", {}) or {}

    rows.append((ts, "market", "fear_greed", "value", fng.get("value")))
    rows.append((ts, "market", "global", "total_mcap_usd", g.get("total_mcap_usd")))
    rows.append((ts, "market", "global", "btc_dominance", g.get("btc_dominance")))
    rows.append((ts, "market", "global", "eth_dominance", g.get("eth_dominance")))

    for ticker, a in report.get("assets", {}).items():
        m = a.get("market", {}) or {}
        t = a.get("technicals", {}) or {}
        d = a.get("derivatives", {}) or {}
        oi_usd = d["open_interest_coin"] * m["price"] if (d.get("open_interest_coin") and m.get("price")) else None
        for metric, val in (
            ("price", m.get("price")), ("pct_24h", m.get("pct_24h")), ("pct_7d", m.get("pct_7d")),
            ("rsi14", t.get("rsi14")), ("trend", t.get("trend")), ("macd_state", t.get("macd_state")),
            ("funding_pct", d.get("funding_rate_pct")), ("oi_usd", oi_usd),
        ):
            rows.append((ts, "asset", ticker, metric, val))

    for cid, c in report.get("categories", {}).items():
        rows.append((ts, "category", c.get("label"), "market_cap", c.get("market_cap")))
        rows.append((ts, "category", c.get("label"), "change_24h", c.get("change_24h")))

    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["ts_utc", "scope", "name", "metric", "value"])
        w.writerows(rows)


def _parse_ts(ts_str):
    try:
        return datetime.strptime(ts_str.replace(" UTC", ""), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except (ValueError, AttributeError):
        return None


def fmt_ago(prev_ts_str, now):
    prev = _parse_ts(prev_ts_str)
    if not prev:
        return "previous run"
    secs = (now - prev).total_seconds()
    if secs < 90:
        return f"{int(secs)}s ago"
    if secs < 5400:
        return f"{int(secs/60)}m ago"
    if secs < 172800:
        return f"{secs/3600:.1f}h ago"
    return f"{secs/86400:.1f}d ago"


def delta_str(curr, prev, pct=False, plus_int=False):
    """Format a delta vs previous value, or '' if not comparable."""
    if curr is None or prev is None:
        return ""
    diff = curr - prev
    if plus_int:
        return f"  (Δ {'+' if diff >= 0 else ''}{int(round(diff))})"
    if pct and prev != 0:
        p = diff / prev * 100
        return f"  (Δ {'+' if p >= 0 else ''}{p:.2f}%)"
    return f"  (Δ {'+' if diff >= 0 else ''}{diff:,.2f})"


# --------------------------------------------------------------------------- #
# Report builder
# --------------------------------------------------------------------------- #
def build_report(skip_funding=False, db_path=DB_PATH_DEFAULT, csv_path=CSV_PATH_DEFAULT, save=True):
    now = datetime.now(timezone.utc)
    report = {"generated_utc": now.strftime("%Y-%m-%d %H:%M:%S UTC"), "assets": {}}

    prev = load_latest_run(db_path)
    prev_assets = (prev or {}).get("assets", {})
    prev_ago = fmt_ago(prev["generated_utc"], now) if prev else None

    print(hr("="))
    print("  LIVE CRYPTO REPORT".ljust(50) + report["generated_utc"])
    print("  data: CoinGecko / alternative.me / OKX (free public APIs)")
    if prev_ago:
        print(f"  comparing against last saved run: {prev_ago}")
    print(hr("="))

    # --- Section 1: Market Pulse --------------------------------------------
    print("\n[1] MARKET PULSE")
    print(hr())

    fng = fetch_fear_greed()
    report["fear_greed"] = fng
    if "error" in fng:
        print(f"  Fear & Greed   : unavailable ({fng['error']})")
    else:
        note = ""
        if fng["yesterday"] is not None:
            d = fng["value"] - fng["yesterday"]
            note = f"  (yesterday {fng['yesterday']}, {'+' if d>=0 else ''}{d})"
        run_delta = delta_str(fng["value"], (prev or {}).get("fear_greed", {}).get("value"), plus_int=True)
        print(f"  Fear & Greed   : {fng['value']} / 100  -> {fng['label']}{note}{run_delta}")

    g = fetch_global()
    report["global"] = g
    if "error" in g:
        print(f"  Global market  : unavailable ({g['error']})")
    else:
        run_delta = delta_str(g["total_mcap_usd"], (prev or {}).get("global", {}).get("total_mcap_usd"), pct=True)
        print(f"  Total mkt cap  : {fmt_usd(g['total_mcap_usd'])}  ({fmt_pct(g['mcap_change_24h'])} 24h){run_delta}")
        print(f"  24h volume     : {fmt_usd(g['total_vol_usd'])}")
        print(f"  BTC dominance  : {g['btc_dominance']:.2f}%   ETH dominance: {g['eth_dominance']:.2f}%")

    # --- Pull market snapshot for all assets in one call --------------------
    ids = [c["coingecko_id"] for c in PORTFOLIO]
    markets, merr = fetch_markets(ids)
    if merr:
        print(f"\n  WARNING: market snapshot failed ({merr}). Prices may be missing.")

    print("\n[2] YOUR PORTFOLIO — PRICE SNAPSHOT")
    print(hr())
    if prev_ago:
        print(f"  ('since' = price change vs last saved run, {prev_ago})")
    print(f"  {'ASSET':<10}{'PRICE':>15}{'24h':>10}{'7d':>10}{'30d':>10}{'since':>11}")
    for coin in PORTFOLIO:
        m = markets.get(coin["coingecko_id"])
        if not m:
            print(f"  {coin['ticker']:<10}{'n/a':>15}")
            continue
        price = m.get("current_price")
        c24 = m.get("price_change_percentage_24h_in_currency")
        c7 = m.get("price_change_percentage_7d_in_currency")
        c30 = m.get("price_change_percentage_30d_in_currency")
        prev_price = prev_assets.get(coin["ticker"], {}).get("market", {}).get("price")
        since = ""
        if prev_price:
            since = fmt_pct((price - prev_price) / prev_price * 100)
        print(f"  {coin['ticker']:<10}{fmt_usd(price):>15}{fmt_pct(c24):>10}{fmt_pct(c7):>10}{fmt_pct(c30):>10}{since:>11}")

    # --- Section 3: Per-asset technicals ------------------------------------
    print("\n[3] TECHNICALS (computed from daily candles)")
    print(hr())
    for coin in PORTFOLIO:
        cid = coin["coingecko_id"]
        time.sleep(0.4)  # gentle pacing
        closes, source = fetch_daily_closes(coin)
        if not closes:
            print(f"\n  {coin['name']} ({coin['ticker']})")
            print("    candles unavailable from OKX and CoinGecko (skipped)")
            report["assets"].setdefault(coin["ticker"], {})["technicals"] = {"error": "no candle data"}
            continue
        analysis = analyze_asset(closes)
        analysis["candle_source"] = source
        analysis["candles"] = len(closes)
        m = markets.get(cid, {})
        report["assets"].setdefault(coin["ticker"], {})
        report["assets"][coin["ticker"]]["market"] = {
            "price": m.get("current_price"),
            "market_cap": m.get("market_cap"),
            "pct_24h": m.get("price_change_percentage_24h_in_currency"),
            "pct_7d": m.get("price_change_percentage_7d_in_currency"),
            "ath": m.get("ath"),
            "ath_change_pct": m.get("ath_change_percentage"),
        }
        report["assets"][coin["ticker"]]["technicals"] = analysis

        print(f"\n  {coin['name']} ({coin['ticker']})  [{source}, {len(closes)} candles]")
        if "error" in analysis:
            print(f"    {analysis['error']} (only {len(closes)} candles)")
            if m.get("ath"):
                print(f"    From ATH       : {fmt_pct(m.get('ath_change_percentage'))} (ATH {fmt_usd(m.get('ath'))})")
            continue
        print(f"    Trend          : {analysis.get('trend','n/a')}")
        print(f"    MA structure   : {analysis.get('ma_cross','n/a')}  "
              f"(50MA {fmt_usd(analysis.get('ma50'))}, 200MA {fmt_usd(analysis.get('ma200'))})")
        rsi_v = analysis.get("rsi14")
        print(f"    RSI(14) daily  : {rsi_v:.1f} -> {analysis.get('rsi_zone')}" if rsi_v else "    RSI(14) daily  : n/a")
        if "macd_state" in analysis:
            print(f"    MACD           : {analysis['macd_state']} (hist {analysis['macd_hist']:.4f})")
        if m.get("ath"):
            print(f"    From ATH       : {fmt_pct(m.get('ath_change_percentage'))} (ATH {fmt_usd(m.get('ath'))})")

    # --- Section 4: Derivatives / flows -------------------------------------
    if not skip_funding:
        print("\n[4] DERIVATIVES — FUNDING & OPEN INTEREST (OKX USDT perp)")
        print(hr())
        print("  Funding > 0 = longs pay shorts (crowd leaning long). Near 0 = balanced.")
        print("  Persistent extreme funding -> crowded positioning -> squeeze risk.")
        for coin in PORTFOLIO:
            inst = coin.get("okx_inst")
            if not inst:
                print(f"  {coin['ticker']:<8} no OKX perp configured")
                continue
            time.sleep(0.3)
            f = fetch_funding(inst)
            report["assets"].setdefault(coin["ticker"], {})["derivatives"] = f
            if "error" in f:
                print(f"  {coin['ticker']:<8} funding unavailable")
                continue
            fr = f.get("funding_rate_pct")
            oi_coin = f.get("open_interest_coin")
            price = markets.get(coin["coingecko_id"], {}).get("current_price")
            oi_usd = oi_coin * price if (oi_coin and price) else None
            fr_str = f"{fr:+.4f}%/8h" if fr is not None else "n/a"
            oi_str = f"OI {fmt_usd(oi_usd)}" if oi_usd else (f"OI {oi_coin:,.0f} {coin['ticker']}" if oi_coin else "OI n/a")
            print(f"  {coin['ticker']:<8} funding {fr_str:<14} {oi_str}")

    # --- Section 5: Sector rotation -----------------------------------------
    print("\n[5] SECTOR ROTATION (CoinGecko category market caps)")
    print(hr())
    cats, cerr = fetch_categories()
    report["categories"] = cats
    if cerr or not cats:
        print(f"  unavailable ({cerr or 'no data'})")
    else:
        prev_cats = (prev or {}).get("categories", {})
        # sort best -> worst by 24h change
        ordered = sorted(cats.items(), key=lambda kv: (kv[1].get("change_24h") is None, -(kv[1].get("change_24h") or 0)))
        print("  Ranked by 24h market-cap change (capital flowing IN at top):")
        print(f"  {'SECTOR':<8}{'MKT CAP':>13}{'24h':>10}{'since last run':>17}")
        for cid, c in ordered:
            chg = c.get("change_24h")
            since = ""
            pcap = prev_cats.get(cid, {}).get("market_cap")
            if pcap and c.get("market_cap"):
                since = fmt_pct((c["market_cap"] - pcap) / pcap * 100)
            chg_str = fmt_pct(chg) if chg is not None else "n/a"
            print(f"  {c['label']:<8}{fmt_usd(c.get('market_cap')):>13}{chg_str:>10}{since:>17}")
        leaders = [c["label"] for _, c in ordered[:2] if c.get("change_24h") is not None]
        laggards = [c["label"] for _, c in ordered[-2:] if c.get("change_24h") is not None]
        if leaders and laggards:
            print(f"\n  Relative strength today: {', '.join(leaders)}  |  Weakest: {', '.join(laggards)}")
            print("  (Rotation is clearest tracked over time — re-run to build the 'since' column.)")

    # --- Save history -------------------------------------------------------
    if save:
        try:
            run_id = save_snapshot(db_path, csv_path, report)
            print(f"\n  History saved: {db_path} (run #{run_id})  +  {csv_path} (tidy CSV)")
        except (sqlite3.Error, OSError) as e:
            print(f"\n  WARNING: could not save history ({e})")

    # --- Honest footer ------------------------------------------------------
    print("\n" + hr("="))
    print("  READING THIS RESPONSIBLY")
    print(hr("="))
    print("  - Every figure above is fetched live or computed from candles. No guesses.")
    print("  - This is a market STATE readout, not advice. It contains no entry/exit")
    print("    prices, no targets, no stop-losses, and no allocation suggestions.")
    print("  - Indicators describe momentum/trend; they do not predict price.")
    print("  - Markets move fast. Re-run for a fresh timestamp before acting on anything.")
    print(hr("="))

    return report


def main():
    parser = argparse.ArgumentParser(description="Live crypto report (free data, no advice).")
    parser.add_argument("--json", action="store_true", help="also dump raw JSON after the report")
    parser.add_argument("--no-funding", action="store_true", help="skip OKX funding/open-interest calls")
    parser.add_argument("--no-save", action="store_true", help="do not write history to SQLite/CSV")
    parser.add_argument("--db", default=DB_PATH_DEFAULT, help=f"SQLite history path (default {DB_PATH_DEFAULT})")
    parser.add_argument("--csv", default=CSV_PATH_DEFAULT, help=f"CSV history path (default {CSV_PATH_DEFAULT})")
    args = parser.parse_args()

    report = build_report(
        skip_funding=args.no_funding,
        db_path=args.db,
        csv_path=args.csv,
        save=not args.no_save,
    )
    if args.json:
        print("\n--- JSON ---")
        print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
