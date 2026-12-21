"""Nightly trend-pullback scanner for a trend-pullback swing setup.

Pulls daily bars for a wide liquid US universe (S&P 500 + S&P 400 + S&P 600 +
Nasdaq-100) plus BTC-USD, applies the base setup mechanically, and writes scan.json.
Account-specific checks (sizing, limits) are done
elsewhere, not here.
"""
import io, json, sys, time, datetime as dt
import numpy as np, pandas as pd, requests, yfinance as yf

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) swing-setup-scanner"}
EXCLUDE = set()                          # ETFs are not in the index lists anyway
MIN_PRICE, MIN_DOLLAR_VOL = 5.0, 20e6    # liquidity floor (20-day avg $ volume)
PULLBACK_WINDOW = 5                      # sessions that make up the pullback
SWING_LOOKBACK = 20                      # sessions before the pullback low searched for the prior (swing) high
# NYSE full-day closures (used to count trading days to earnings)
NYSE_HOLIDAYS = [
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19",
    "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18",
    "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
]



def fetch(tickers, auto_adjust):
    """Download daily bars, retrying tickers that came back empty.

    yfinance's threaded download can lose tickers to transient errors (e.g. its
    sqlite cache reporting "database is locked"), so empty ones are retried
    up to twice more, without threads.
    """
    frames, todo = {}, list(tickers)
    for attempt in range(3):
        if not todo:
            break
        if attempt:
            time.sleep(5)
        try:
            data = yf.download(todo, period="2y", interval="1d", group_by="ticker",
                               auto_adjust=auto_adjust, progress=False, threads=(attempt == 0))
        except Exception:
            continue
        if data is None or data.empty or not isinstance(data.columns, pd.MultiIndex):
            continue
        have = set(data.columns.get_level_values(0))
        for t in todo:
            if t in have:
                df = data[t].dropna(how="all")
                if len(df):
                    frames[t] = df
        todo = [t for t in todo if t not in frames]
    return frames

def wiki_tickers(url, cols=("Symbol", "Ticker")):
    html = requests.get(url, headers=UA, timeout=30).text
    out = set()
    for t in pd.read_html(io.StringIO(html)):
        for c in cols:
            if c in t.columns and len(t) > 90:
                out |= {str(s).strip().replace(".", "-") for s in t[c]}
    return out


def universe():
    u = set()
    for url in ("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
                "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
                "https://en.wikipedia.org/wiki/Nasdaq-100"):
        try:
            u |= wiki_tickers(url)
        except Exception as e:
            print("universe source failed:", url, e, file=sys.stderr)
    return sorted(t for t in u if t and t not in EXCLUDE and t != "NAN")


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def clean(df):
    """Sort by date and keep one row per day: Yahoo sometimes repeats the last day,
    which would make 'prior day's high' the same bar and hide a real trigger."""
    df = df.sort_index()
    return df[~df.index.normalize().duplicated(keep="last")]


def evaluate(df, is_stock=True):
    """Return (result dict, reason-it-failed or None)."""
    df = clean(df.dropna(subset=["Close", "High", "Low"]))
    if len(df) < 220:
        return None, "history<220"
    c, h, l = df["Close"], df["High"], df["Low"]
    s20, s50, s200 = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    r = rsi(c)
    i = -1
    last = {"date": str(df.index[i].date()), "close": float(c.iloc[i]),
            "high": float(h.iloc[i]), "low": float(l.iloc[i]),
            "prevHigh": float(h.iloc[i - 1]), "sma20": float(s20.iloc[i]),
            "sma50": float(s50.iloc[i]), "sma200": float(s200.iloc[i]),
            "rsi": float(r.iloc[i])}
    if is_stock:
        dv = (c * df["Volume"]).iloc[-20:].mean()
        last["avgDollarVol"] = float(dv)
        if last["close"] < MIN_PRICE or dv < MIN_DOLLAR_VOL:
            return last, "illiquid"
    # 1. trend
    if not (last["close"] > last["sma200"] and last["sma50"] > last["sma200"]):
        return last, "trend"
    # 2. pullback area (rulebook #4): ANY of the last 5 daily lows within -2%..+3% of that
    #    day's SMA50, or within 2% of that day's SMA20 when SMA20 > SMA50 > SMA200
    w = slice(-PULLBACK_WINDOW, None)
    z50 = z20 = False
    for j in range(len(df) - PULLBACK_WINDOW, len(df)):
        lj, a20, a50, a200 = l.iloc[j], s20.iloc[j], s50.iloc[j], s200.iloc[j]
        z50 = z50 or (a50 * 0.98 <= lj <= a50 * 1.03)
        z20 = z20 or (a20 > a50 > a200 and abs(lj / a20 - 1) <= 0.02)
    if not (z50 or z20):
        return last, "no pullback to 20/50"
    pb_low = float(l.iloc[w].min())          # the stop goes under the lowest low of the pullback
    pb_idx = l.iloc[w].idxmin()
    k = df.index.get_loc(pb_idx)
    last["pullbackTo"] = "SMA50" if z50 else "SMA20"
    last["pullbackLow"] = pb_low
    last["pullbackDate"] = str(pb_idx.date())
    # RSI 35-50 during the pullback (lowest RSI of the window), never below 35
    rmin = float(r.iloc[w].min())
    last["pullbackRsi"] = rmin
    if not (35 <= rmin <= 50):
        return last, "rsi"
    # prior high = the swing high the pullback came from: the highest high in the
    # SWING_LOOKBACK sessions before the pullback low (not an older, higher peak)
    hist = df.iloc[max(0, k - SWING_LOOKBACK):k]
    if not len(hist):
        return last, "target below entry"
    hi_idx = hist["High"].idxmax()
    target = float(hist["High"].max())
    # 3. trigger: today's close above the previous day's high
    if not last["close"] > last["prevHigh"]:
        return last, "no trigger"
    entry = round(last["high"] * 1.001 + (0.01 if is_stock else 0), 2)
    stop = round(pb_low * 0.99, 2)
    if entry <= stop:
        return last, "target below entry"
    prior_high = target
    if not is_stock:
        # BTC only (rulebook 2026-12-21-02): target = prior high, or 2R when the prior
        # high is closer than 2R. Stocks keep the strict rule: closer than 2R = no trade.
        floor = round(entry + 2 * (entry - stop), 2)
        if target < floor:
            target = floor
            last["targetRule"] = "2R (prior high closer)"
        else:
            last["targetRule"] = "prior high"
    if target <= entry:
        return last, "target below entry"
    rr = (target - entry) / (entry - stop)
    last.update(entry=entry, stop=stop, target=round(target, 2),
                priorHigh=round(prior_high, 2),
                targetDate=str(hi_idx.date()), rr=round(rr, 2))
    if rr < 2 - 1e-9:
        return last, "rr<2"
    return last, None


def earnings_next(t):
    """Next earnings date on or after today (UTC run date). Yahoo's calendar can still
    list a report that just happened, so past dates are ignored."""
    today = dt.datetime.now(dt.timezone.utc).date()
    try:
        cal = yf.Ticker(t).calendar
        d = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if d:
            days = [x.date() if isinstance(x, dt.datetime) else x for x in d]
            fut = [x for x in days if x >= today]
            if fut:
                return str(min(fut))
    except Exception:
        pass
    try:
        ed = yf.Ticker(t).get_earnings_dates(limit=6)
        fut = [x for x in ed.index if x.date() >= today]
        if fut:
            return str(min(fut).date())
    except Exception:
        pass
    return None


def trading_days_until(date_str, today):
    d = pd.Timestamp(date_str).date()
    return int(np.busday_count(today, d, holidays=NYSE_HOLIDAYS))


def drop_unfinished_us_bar(df, ny_now):
    """Drop today's bar if the US session has not closed yet (manual runs in US hours)."""
    if len(df) and df.index[-1].date() == ny_now.date() and (ny_now.hour, ny_now.minute) < (16, 30):
        return df.iloc[:-1]
    return df


def bar(df):
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    r = df.iloc[-1]
    return [str(df.index[-1].date()), round(float(r["Open"]), 4), round(float(r["High"]), 4),
            round(float(r["Low"]), 4), round(float(r["Close"]), 4)]


def coinbase_btc_days(first, last):
    """Completed UTC daily BTC-USD candles from Coinbase Exchange's public API, as
    {date: row}. Second source for days Yahoo has not finished yet."""
    r = requests.get("https://api.exchange.coinbase.com/products/BTC-USD/candles", headers=UA, timeout=20,
                     params={"granularity": 86400, "start": f"{first}T00:00:00Z",
                             "end": f"{last + dt.timedelta(days=1)}T00:00:00Z"})
    r.raise_for_status()
    out = {}
    for t, lo, hi, op, cl, vol in r.json():          # [time, low, high, open, close, volume]
        d = dt.datetime.fromtimestamp(t, dt.timezone.utc).date()
        if first <= d <= last:
            out[d] = {"Open": float(op), "High": float(hi), "Low": float(lo), "Close": float(cl), "Volume": float(vol)}
    return out


def fill_btc_days(btc, now, out):
    """Yahoo's daily BTC series often lacks the last completed UTC day for hours (on
    weekends until ~05:00 UTC). Build any missing completed day(s) from Yahoo hourly bars,
    else from Coinbase daily candles, so the BTC check is never a day late."""
    yday = now.date() - dt.timedelta(days=1)
    if not len(btc) or btc.index[-1].date() >= yday:
        return btc
    first = btc.index[-1].date() + dt.timedelta(days=1)
    days, got = [], {}
    d = first
    while d <= yday:
        days.append(d)
        d += dt.timedelta(days=1)
    try:
        h = yf.Ticker("BTC-USD").history(period="5d", interval="1h", auto_adjust=True)
        h.index = h.index.tz_convert("UTC") if h.index.tz is not None else h.index.tz_localize("UTC")
        for d in days:
            day = h[h.index.date == d]
            if len(day) == 24 and day.index[-1].hour == 23:  # a complete UTC day: all 24 hourly bars, last one 23:00
                got[d] = ({"Open": float(day["Open"].iloc[0]), "High": float(day["High"].max()),
                           "Low": float(day["Low"].min()), "Close": float(day["Close"].iloc[-1]),
                           "Volume": float(day["Volume"].sum())}, "Yahoo hourly")
    except Exception as e:
        out["errors"].append(f"BTC hourly fill failed: {e}")
    if any(d not in got for d in days):
        try:
            cb = coinbase_btc_days(first, yday)
            for d in days:
                if d not in got and d in cb:
                    got[d] = (cb[d], "Coinbase daily")
        except Exception as e:
            out["errors"].append(f"BTC Coinbase fill failed: {e}")
    rows, idx, src = [], [], []
    for d in days:                                   # only consecutive days: never leave a gap
        if d not in got:
            break
        rows.append(got[d][0])
        ts = pd.Timestamp(d)
        idx.append(ts.tz_localize(btc.index.tz) if btc.index.tz is not None else ts)
        src.append(f"{d} ({got[d][1]})")
    if rows:
        add = pd.DataFrame(rows, index=pd.DatetimeIndex(idx))
        btc = pd.concat([btc, add[[c for c in add.columns if c in btc.columns]]])
        out.setdefault("notes", []).append("BTC daily bar(s) built from second source: " + ", ".join(src))
    return btc


def last_completed_session(ny_now):
    """Most recent NYSE session whose close (16:30 NY, with margin) has passed."""
    d = ny_now.date()
    if (ny_now.hour, ny_now.minute) < (16, 30):
        d -= dt.timedelta(days=1)
    while d.weekday() >= 5 or str(d) in NYSE_HOLIDAYS:
        d -= dt.timedelta(days=1)
    return str(d)


def nan_to_none(o):
    """scan.json is read by JavaScript, whose JSON.parse rejects NaN."""
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    if isinstance(o, dict):
        return {k: nan_to_none(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [nan_to_none(v) for v in o]
    return o


def degraded(o):
    f = o.get("stats", {}).get("failReasons", {})
    return len(o.get("errors", [])) + f.get("stale", 0) + f.get("no data", 0)


def existing_is_complete(now, ny_now, path="scan.json"):
    """True when scan.json already holds a clean scan of the latest session and of
    yesterday's BTC day, so a repeat run (the workflow fires every 30 min) can stop
    instead of re-downloading everything and maybe overwriting it with a worse copy."""
    try:
        o = json.load(open(path))
    except Exception:
        return False
    return (o.get("session") == last_completed_session(ny_now)
            and o.get("regime", {}).get("btc", {}).get("date") == str(now.date() - dt.timedelta(days=1))
            and o.get("stats", {}).get("universe", 0) >= 800 and degraded(o) <= 5)


def main():
    now = dt.datetime.now(dt.timezone.utc)
    ny_now = pd.Timestamp.now(tz="America/New_York")
    if "--force" not in sys.argv and existing_is_complete(now, ny_now):
        print("scan.json already complete for this session; nothing to do")
        return
    try:
        prev = json.load(open("scan.json"))
    except Exception:
        prev = {}
    out = {"generatedAt": now.isoformat(timespec="seconds"), "regime": {}, "setups": [],
           "nearMisses": [], "quotes": {}, "stats": {}, "errors": []}

    # Regime: S&P 500 and BTC vs their 200-day SMA (last completed daily bar)
    idx = fetch(["^GSPC", "BTC-USD"], auto_adjust=True)
    missing = [t for t in ("^GSPC", "BTC-USD") if t not in idx]
    if missing:
        sys.exit(f"regime data missing after retries: {missing}")
    spx = drop_unfinished_us_bar(clean(idx["^GSPC"].dropna()), ny_now)
    btc = clean(idx["BTC-USD"].dropna())
    if now.year > int(NYSE_HOLIDAYS[-1][:4]):
        out["errors"].append("NYSE_HOLIDAYS list has run out: add the new year's holidays")
    print("BTC raw tail:", [str(i) for i in btc.index[-3:]], file=sys.stderr)
    if len(btc) and btc.index[-1].date() >= now.date():
        btc = btc.iloc[:-1]                         # drop the unfinished UTC day
    btc = fill_btc_days(btc, now, out)
    # One documented method: Yahoo daily closes (^GSPC, BTC-USD), simple average of the
    # last 200 completed daily closes, compared with the last completed daily close.
    for name, d in (("stocks", spx), ("btc", btc)):
        c = d["Close"]
        sma = c.rolling(200).mean()
        out["regime"][name] = {"date": str(d.index[-1].date()), "close": round(float(c.iloc[-1]), 2),
                               "sma200": round(float(sma.iloc[-1]), 2),
                               "pctVsSma200": round(float(c.iloc[-1] / sma.iloc[-1] - 1) * 100, 2),
                               "open": bool(c.iloc[-1] > sma.iloc[-1]),
                               "method": "close > SMA(200) of daily closes, Yahoo " + ("^GSPC" if name == "stocks" else "BTC-USD (UTC days)"),
                               "last5": [[str(i.date()), round(float(x), 2), round(float(y), 2)]
                                         for i, x, y in zip(c.index[-5:], c.iloc[-5:], sma.iloc[-5:])]}
    session = out["regime"]["stocks"]["date"]
    out["session"] = session
    out["quotes"]["BTC"] = bar(btc)

    # BTC setup (always evaluated; the regime filter is applied downstream)
    if True:
        res, why = evaluate(btc, is_stock=False)
        if why is None:
            out["setups"].append({"asset": "BTC", "market": "Crypto", **res})
        elif why in ("no trigger", "rr<2"):
            out["nearMisses"].append({"asset": "BTC", "why": why, **(res or {})})

    # Stocks
    tickers = universe()
    out["stats"]["universe"] = len(tickers)
    if len(tickers) < 800:
        out["errors"].append(f"universe only {len(tickers)} tickers (index list download failed?)")
    fails = {}
    if tickers:  # always scanned; the regime filter is applied downstream
        cands = []
        for b in range(0, len(tickers), 100):
            chunk = tickers[b:b + 100]
            data = fetch(chunk, auto_adjust=False)
            for t in chunk:
                try:
                    df = data.get(t)
                    if df is None or df.empty:
                        fails["no data"] = fails.get("no data", 0) + 1
                        continue
                    # Yahoo sometimes serves the latest bar with a NaN close for hours;
                    # such a row must count as stale, not be silently skipped by evaluate()
                    df = drop_unfinished_us_bar(clean(df.dropna(subset=["Open", "High", "Low", "Close"])), ny_now)
                    if len(df):
                        out["quotes"][t] = bar(df)
                    if not len(df) or str(df.index[-1].date()) != session:
                        fails["stale"] = fails.get("stale", 0) + 1
                        continue
                    res, why = evaluate(df)
                    if why is None:
                        cands.append({"asset": t, "market": "US stock", **res})
                    else:
                        fails[why] = fails.get(why, 0) + 1
                        if why in ("no trigger", "rr<2"):
                            out["nearMisses"].append({"asset": t, "why": why,
                                                      "close": res["close"], "rsi": round(res["rsi"], 1),
                                                      "pullbackRsi": round(res["pullbackRsi"], 1) if "pullbackRsi" in res else None,
                                                      "pullbackTo": res.get("pullbackTo"),
                                                      "sma50": round(res["sma50"], 2), "prevHigh": round(res["prevHigh"], 2),
                                                      "rr": res.get("rr")})
                except Exception as e:
                    out["errors"].append(f"{t}: {e}")
        today = pd.Timestamp(session).date()
        for s in cands:
            ed = earnings_next(s["asset"])
            s["earnings"] = ed
            if ed:
                s["earningsTradingDays"] = trading_days_until(ed, today)
                if s["earningsTradingDays"] <= 10:
                    fails["earnings<=10d"] = fails.get("earnings<=10d", 0) + 1
                    continue
            try:
                info = yf.Ticker(s["asset"]).info
                s["sector"] = info.get("sector")
                s["name"] = info.get("shortName")
                s["quoteType"] = info.get("quoteType")
            except Exception:
                s["sector"] = None
            out["setups"].append(s)
    out["stats"]["failReasons"] = fails
    out["stats"]["setups"] = len(out["setups"])
    # never replace a scan of the same session with a more degraded one
    if prev.get("session") == out["session"] and degraded(out) > degraded(prev) + 5:
        if prev.get("regime", {}).get("btc", {}).get("date") == out["regime"]["btc"]["date"]:
            print(f"new run more degraded ({degraded(out)}) than the existing scan ({degraded(prev)}); kept the existing file")
            return
        # BTC moved on a day but the stock data got worse: keep the earlier stock results,
        # take only the newer BTC regime, quote and setup
        print(f"stock data more degraded ({degraded(out)} vs {degraded(prev)}); kept earlier stock results, updated BTC")
        new_btc = {k: out[k] for k in ("generatedAt",)}
        btc_reg, btc_q = out["regime"]["btc"], out["quotes"].get("BTC")
        btc_set = [s for s in out["setups"] if s.get("asset") == "BTC"]
        btc_nm = [s for s in out["nearMisses"] if s.get("asset") == "BTC"]
        notes = out.get("notes", [])
        out = prev
        out["regime"]["btc"] = btc_reg
        if btc_q:
            out["quotes"]["BTC"] = btc_q
        out["setups"] = [s for s in out.get("setups", []) if s.get("asset") != "BTC"] + btc_set
        out["nearMisses"] = btc_nm + [s for s in out.get("nearMisses", []) if s.get("asset") != "BTC"]
        out.setdefault("stats", {})["setups"] = len(out["setups"])
        out["stocksGeneratedAt"] = out.get("stocksGeneratedAt") or out.get("generatedAt")
        out["generatedAt"] = new_btc["generatedAt"]     # readers judge freshness by this
        out["btcUpdatedAt"] = new_btc["generatedAt"]
        out["notes"] = [n for n in out.get("notes", []) if not n.startswith("BTC daily bar")] + notes
    with open("scan.json", "w") as f:
        json.dump(nan_to_none(out), f, indent=1, default=float, allow_nan=False)
    print(json.dumps({k: out[k] for k in ("session", "regime", "stats")}, indent=1))
    print("setups:", [s["asset"] for s in out["setups"]])


if __name__ == "__main__":
    main()
