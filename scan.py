"""Nightly trend-pullback scanner for a trend-pullback swing setup.

Pulls daily bars for a wide liquid US universe (S&P 500 + S&P 400 + S&P 600 +
Nasdaq-100) plus BTC-USD, applies the base setup mechanically, and writes scan.json.
Account-specific checks (sizing, limits) are done
elsewhere, not here.

It also keeps a paper-only "lab" block in scan.json: two other methods replayed from
price history so their results can be compared with the live setup. The lab never
creates a setup, a near miss or an error of the live scan.
"""
import hashlib, io, json, sys, time, datetime as dt
import numpy as np, pandas as pd, requests, yfinance as yf

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) swing-setup-scanner"}
EXCLUDE = set()                          # ETFs are not in the index lists anyway
MIN_PRICE, MIN_DOLLAR_VOL = 5.0, 20e6    # liquidity floor (20-day avg $ volume)
PULLBACK_WINDOW = 5                      # sessions that make up the pullback
SWING_LOOKBACK = 20                      # sessions before the pullback low searched for the prior (swing) high
# Paper lab (approved 2026-12-22, paper only, never real orders)
LAB_START = "2026-12-22"                 # first signal day of the paper test
S7_HIGH, S7_ATR_N, S7_ATR_K = 100, 14, 2.5   # breakout look-back, ATR length, stop distance in ATRs
S7_MAX_HOLD = 250                        # sessions; keeps every open trade inside the 2-year download
B1_STOP = 0.08                           # BTC rule: fixed stop this far under the entry
LAB_MAX_PICKS = 2                        # pot-sized subset: at most this many stock picks open at once
# NYSE full-day closures (used to count trading days to earnings)
NYSE_HOLIDAYS = [
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19",
    "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18",
    "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
]
# NYSE early closes (13:00 New York): the last regular hourly bar starts at 12:30, not 15:30
NYSE_EARLY_CLOSES = ["2026-11-27", "2026-12-24", "2027-11-26"]
# Holes: Yahoo sometimes leaves out a whole session in the middle of a daily series (Dec 22 2026
# was missing on the Dec 24 run), which silently shifts the prior day's high, the RSI and the
# averages. Every series is checked for holes over the last GAP_WINDOW sessions (covers the
# SMA50, the RSI, the 20-session swing look-back and the 5-session pullback); up to MAX_REBUILD
# missing sessions per ticker are rebuilt from Yahoo hourly bars, anything else counts as "gap".
# An unscheduled NYSE closure must be added to NYSE_HOLIDAYS, or every ticker shows a gap.
GAP_WINDOW = 60
MAX_REBUILD = 3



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
            "prevHigh": float(h.iloc[i - 1]), "prevDate": str(df.index[i - 1].date()), "sma20": float(s20.iloc[i]),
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


def lab_s7(df, t, filter_on, start=None):
    """Paper method S7 for one stock, replayed over the downloaded history.
    Signal: the first close above the highest high of the prior 100 sessions, with
    close > SMA200, SMA50 > SMA200, the liquidity floor, and the market filter on that day.
    Entry: the next session's open (no trade if it opens at or under the stop).
    Stop: 2.5 x ATR(14) under the signal close, never moved.
    Exit: the stop, or the open after a close under the SMA50. No target."""
    start = start or LAB_START
    df = clean(df.dropna(subset=["Open", "High", "Low", "Close"]))
    n = len(df)
    if n < 220:
        return []
    o, h, l, c = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    cs = df["Close"]
    s50, s200 = cs.rolling(50).mean().to_numpy(), cs.rolling(200).mean().to_numpy()
    pc = cs.shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    atr = tr.rolling(S7_ATR_N).mean().to_numpy()
    dv = (cs * df["Volume"]).rolling(20).mean().to_numpy()
    hh = df["High"].rolling(S7_HIGH).max().shift(1).to_numpy()
    dates = [str(d.date()) for d in df.index]
    with np.errstate(invalid="ignore"):
        br = c > hh
    out, busy = [], -1
    for i in range(200, n):
        if dates[i] < start or i < busy or not br[i] or br[i - 1]:
            continue
        if not (c[i] > s200[i] and s50[i] > s200[i] and c[i] >= MIN_PRICE and dv[i] >= MIN_DOLLAR_VOL
                and atr[i] > 0 and filter_on.get(dates[i])):
            continue
        E = float(c[i])
        S = E - S7_ATR_K * float(atr[i])
        tr_ = {"id": f"S7-{dates[i]}-{t}", "asset": t, "signalDate": dates[i], "signalClose": round(E, 4),
               "stop": round(S, 4), "status": "pending"}
        f = i + 1
        if f >= n:                                   # signal on the latest bar: entry is the next open
            out.append(tr_)
            break
        fill = float(o[f])
        if fill <= S:
            continue
        tr_.update(status="open", fillDate=dates[f], fill=round(fill, 4))
        done = None
        for j in range(f, n):
            if l[j] <= S:
                done = ((min(float(o[j]), S) if j > f else S), "stop", j)
            elif c[j] < s50[j]:
                if j + 1 < n:
                    done = (float(o[j + 1]), "close under 50-day", j + 1)
                else:
                    tr_["exitAtNextOpen"] = True
            elif j - f + 1 >= S7_MAX_HOLD:
                done = (float(c[j]), "max hold", j)
            if done or tr_.get("exitAtNextOpen"):
                break
        if done:
            px, why, xj = done
            tr_.update(status="closed", exitDate=dates[xj], exit=round(px, 4), exitReason=why,
                       r=round((px - fill) / (E - S), 3), pct=round((px / fill - 1) * 100, 2), sessions=xj - f + 1)
            busy = xj
            out.append(tr_)
        else:
            tr_.update(last=round(float(c[-1]), 4), lastDate=dates[-1], sma50=round(float(s50[-1]), 4),
                       r=round((float(c[-1]) - fill) / (E - S), 3), pct=round((float(c[-1]) / fill - 1) * 100, 2),
                       sessions=n - f)
            out.append(tr_)
            break
    return out


def lab_b1(btc, carry=None, start=None):
    """Paper method B1 for BTC, replayed over the downloaded UTC days.
    Entry: the close of the first day back above the SMA200 (after a close at or under it).
    Stop: 8% under the entry, never moved. Exit: the stop, or the first close at or under the SMA200.
    After a stop-out the rule waits for a new close under and back above the SMA200.
    carry = an open trade from the last file that started before the replay window."""
    start = start or LAB_START
    c, lo = btc["Close"].to_numpy(float), btc["Low"].to_numpy(float)
    sma = btc["Close"].rolling(200).mean().to_numpy()
    dates = [str(d.date()) for d in btc.index]
    trades, pos, armed = [], None, True
    if carry and len(dates) > 200 and carry.get("entryDate", "9") < dates[200]:
        pos = {k: carry[k] for k in ("id", "asset", "entryDate", "entry", "stop")}
    for i in range(200, len(c)):
        above = bool(c[i] > sma[i])
        if dates[i] < start and not pos:
            armed = not above
            continue
        if pos:
            if dates[i] <= pos["entryDate"]:
                continue
            px = why = None
            if lo[i] <= pos["stop"]:
                px, why, armed = pos["stop"], "stop", False
            elif not above:
                px, why, armed = float(c[i]), "close under 200-day", True
            if why:
                pos.update(status="closed", exitDate=dates[i], exit=round(px, 2), exitReason=why,
                           r=round((px - pos["entry"]) / (pos["entry"] - pos["stop"]), 3),
                           pct=round((px / pos["entry"] - 1) * 100, 2))
                trades.append(pos)
                pos = None
        elif not above:
            armed = True
        elif armed:
            e = float(c[i])
            pos = {"id": f"B1-{dates[i]}", "asset": "BTC", "entryDate": dates[i], "entry": round(e, 2),
                   "stop": round(e * (1 - B1_STOP), 2)}
            armed = False
    if pos:
        pos.update(status="open", last=round(float(c[-1]), 2), lastDate=dates[-1],
                   r=round((float(c[-1]) - pos["entry"]) / (pos["entry"] - pos["stop"]), 3),
                   pct=round((float(c[-1]) / pos["entry"] - 1) * 100, 2))
        trades.append(pos)
    state = {"date": dates[-1], "close": round(float(c[-1]), 2), "sma200": round(float(sma[-1]), 2),
             "above": bool(c[-1] > sma[-1]), "inTrade": bool(pos), "waitingForNewCross": bool(not pos and not armed)}
    return trades, state


def lab_merge(prev_trades, new_trades, evaluated=None):
    """Closed trades are kept for good. A trade recomputed tonight replaces its old copy and
    keeps its pick flag. An open or pending trade that tonight's data no longer produces
    (it never filled, or the data was revised) is marked void; if its ticker had no fresh
    data tonight it is kept as it was."""
    new = {x["id"]: x for x in new_trades}
    out = []
    for p in prev_trades or []:
        if p.get("id") in new:
            if "pick" in p:
                new[p["id"]]["pick"] = p["pick"]
            continue
        if p.get("status") in ("open", "pending") and (evaluated is None or p.get("asset") in evaluated):
            p = {**p, "status": "void", "note": "did not fill, or the signal is gone after a data revision"}
        out.append(p)
    return sorted(out + list(new.values()), key=lambda x: x["id"])


def lab_picks(trades):
    """Mark a pot-sized subset once and for all: a new trade becomes a pick only while fewer
    than LAB_MAX_PICKS picks are open or pending, taken in a fixed pseudo-random order."""
    live = sum(1 for x in trades if x.get("pick") and x.get("status") in ("open", "pending"))
    fresh = [x for x in trades if "pick" not in x]
    for x in sorted(fresh, key=lambda x: (x.get("signalDate", ""), hashlib.sha1(x["id"].encode()).hexdigest())):
        x["pick"] = bool(x.get("status") in ("open", "pending") and live < LAB_MAX_PICKS)
        live += x["pick"]


def lab_stats(trades):
    cl = [x for x in trades if x.get("status") == "closed" and x.get("r") is not None]
    rs = [x["r"] for x in cl]
    return {"closed": len(cl), "wins": sum(1 for r in rs if r > 0),
            "avgR": round(sum(rs) / len(rs), 3) if rs else None, "sumR": round(sum(rs), 2),
            "open": sum(1 for x in trades if x.get("status") == "open"),
            "pending": sum(1 for x in trades if x.get("status") == "pending")}


def lab_pack(x):
    """One trade that is not a pick, as a short line, to keep scan.json small."""
    return "|".join(str(x.get(k, "")) for k in ("id", "asset", "signalDate", "status", "fillDate", "exitDate", "r", "pct", "exitReason"))


def lab_unpack(line):
    v = (line.split("|") + [""] * 9)[:9]
    x = {"id": v[0], "asset": v[1], "signalDate": v[2], "status": v[3], "pick": False}
    for k, val in zip(("fillDate", "exitDate", "r", "pct", "exitReason"), v[4:]):
        if val != "":
            x[k] = float(val) if k in ("r", "pct") else val
    return x


def lab_s7_block(prev_lab, new_trades, evaluated, session, filter_today):
    p = (prev_lab or {}).get("s7") or {}
    old = list(p.get("trades") or [])
    for line in p.get("log") or []:
        try:
            old.append(lab_unpack(line))
        except Exception:
            pass
    trades = lab_merge(old, new_trades, evaluated)
    lab_picks(trades)
    # full detail for the picks; one short line for every other trade (voided ones are dropped)
    picks = [x for x in trades if x.get("pick")]
    log = [lab_pack(x) for x in trades if not x.get("pick") and x.get("status") != "void"]
    return {"rule": "New 100-day high in an uptrend with the market filter on; buy the next open; stop 2.5 ATR under "
                    "the signal close; exit at the open after a close under the 50-day average. Paper only.",
            "session": session, "filterOn": bool(filter_today),
            "signalsThisSession": sum(1 for x in trades if x.get("signalDate") == session and x.get("status") != "void"),
            "stats": {"all": lab_stats(trades), "picks": lab_stats(picks)},
            "trades": picks, "log": log,
            "logFields": "id|asset|signalDate|status|fillDate|exitDate|r|pct|exitReason"}


def lab_b1_block(prev_lab, btc):
    prev = ((prev_lab or {}).get("b1") or {}).get("trades") or []
    carry = next((x for x in prev if x.get("status") == "open"), None)
    new, state = lab_b1(btc, carry)
    trades = lab_merge(prev, new)
    return {"rule": "Hold BTC from the first close back above its 200-day average until a close at or under it; "
                    "fixed stop 8% under the entry. Paper only.",
            "state": state, "stats": lab_stats(trades), "trades": trades}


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


def previous_session(session):
    """The NYSE session before `session` (a YYYY-MM-DD string)."""
    d = dt.date.fromisoformat(session) - dt.timedelta(days=1)
    while d.weekday() >= 5 or str(d) in NYSE_HOLIDAYS:
        d -= dt.timedelta(days=1)
    return str(d)


def nyse_sessions(last, n):
    """The n NYSE sessions ending at `last` (YYYY-MM-DD), oldest first."""
    out, d = [], dt.date.fromisoformat(last)
    while len(out) < n:
        if d.weekday() < 5 and str(d) not in NYSE_HOLIDAYS:
            out.append(str(d))
        d -= dt.timedelta(days=1)
    return out[::-1]


def missing_sessions(df, last, n=GAP_WINDOW):
    """NYSE sessions of the last n up to `last` that the daily frame lacks (only from its first row on)."""
    if not len(df):
        return []
    have = {str(x.date()) for x in df.index}
    first = str(df.index[0].date())
    return [s for s in nyse_sessions(last, n) if s >= first and s not in have]


def hourly_bars(tickers, sessions, auto_adjust):
    """{ticker: {session: daily bar}} built from Yahoo's hourly regular-session bars.

    Second path for the nights when Yahoo has no valid daily bar for a session (2026-12-10,
    2026-12-23 and the Dec 22 hole of 2026-12-24). A session is returned only when its hourly
    bars cover all of it: first bar 09:30 New York, last bar 15:30 (12:30 or 13:00 on an early close).
    Anything else is left out, so the ticker stays stale or gapped as before."""
    got = {}
    tickers, sessions = list(tickers), sorted(set(sessions))
    if not tickers or not sessions:
        return got
    recent = nyse_sessions(last_completed_session(pd.Timestamp.now(tz="America/New_York")), 70)
    back = sum(1 for x in recent if x >= sessions[0]) or 1     # sessions from the oldest one asked for to today
    period = "5d" if back <= 4 else "1mo" if back <= 19 else "3mo"
    try:
        data = yf.download(tickers, period=period, interval="1h", group_by="ticker",
                           auto_adjust=auto_adjust, progress=False, threads=True, prepost=False)
    except Exception:
        return got
    if data is None or data.empty or not isinstance(data.columns, pd.MultiIndex) or data.index.tz is None:
        return got
    data = data.copy()
    data.index = data.index.tz_convert("America/New_York")
    have = set(data.columns.get_level_values(0))
    dates = [str(d) for d in data.index.date]
    for session in sessions:
        day = data[[d == session for d in dates]]
        # an early close ends at 13:00: Yahoo's 12:30 bar can be empty, with the last trades in a 13:00 bar
        last_start = {(12, 30), (13, 0)} if session in NYSE_EARLY_CLOSES else {(15, 30)}
        for t in tickers:
            if t not in have:
                continue
            h = day[t].dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
            if not len(h):
                continue
            a, b = h.index[0], h.index[-1]
            if (a.hour, a.minute) != (9, 30) or (b.hour, b.minute) not in last_start:
                continue
            vol = float(h["Volume"].sum()) if "Volume" in h.columns else 0.0
            got.setdefault(t, {})[session] = {
                "Open": float(h["Open"].iloc[0]), "High": float(h["High"].max()), "Low": float(h["Low"].min()),
                "Close": float(h["Close"].iloc[-1]), "Volume": vol if vol == vol else 0.0}
    return got


def hourly_session_bars(tickers, session, auto_adjust):
    """One daily bar per ticker for `session`, built from Yahoo's hourly bars (see hourly_bars)."""
    return {t: v[session] for t, v in hourly_bars(tickers, [session], auto_adjust).items() if session in v}


def add_session_bar(df, session, row):
    """Append a rebuilt daily bar to a cleaned daily frame, keeping its columns and index type."""
    ts = pd.Timestamp(session)
    if df.index.tz is not None:
        ts = ts.tz_localize(df.index.tz)
    vals = {c: (row[c] if c in row else row["Close"] if c == "Adj Close" else np.nan) for c in df.columns}
    return pd.concat([df, pd.DataFrame([vals], index=pd.DatetimeIndex([ts]), columns=df.columns)]).sort_index()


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


def kraken_btc_days(first, last):
    """Completed UTC daily XBT/USD candles from Kraken's public API, as {date: row}.
    Third source, used only when Yahoo hourly bars and Coinbase both fail."""
    since = int(dt.datetime.combine(first - dt.timedelta(days=1), dt.time(), dt.timezone.utc).timestamp())
    r = requests.get("https://api.kraken.com/0/public/OHLC", headers=UA, timeout=20,
                     params={"pair": "XBTUSD", "interval": 1440, "since": since})
    r.raise_for_status()
    j = r.json()
    if j.get("error"):
        raise RuntimeError(f"Kraken: {j['error']}")
    rows = next(v for k, v in j["result"].items() if k != "last")
    out = {}
    for t, op, hi, lo, cl, _vwap, vol, _n in rows:   # [time, open, high, low, close, vwap, volume, count]
        d = dt.datetime.fromtimestamp(int(t), dt.timezone.utc).date()
        if first <= d <= last:                         # the last row is today's unfinished candle: never taken
            out[d] = {"Open": float(op), "High": float(hi), "Low": float(lo), "Close": float(cl), "Volume": float(vol)}
    return out


def missing_btc_days(btc, last, n=GAP_WINDOW):
    """UTC days of the last n up to `last` (a date) that the daily BTC frame lacks (from its first row on)."""
    if not len(btc):
        return []
    have = {i.date() for i in btc.index}
    first = btc.index[0].date()
    return [d for d in (last - dt.timedelta(days=k) for k in range(n - 1, -1, -1)) if d >= first and d not in have]


def fill_btc_days(btc, now, out):
    """Yahoo's daily BTC series often lacks the last completed UTC day for hours (on
    weekends until ~05:00 UTC), and can have a hole. Build any missing completed day(s) of
    the last GAP_WINDOW days from Yahoo hourly bars, else Coinbase daily candles, else Kraken
    daily candles, so the BTC check is never a day late and its prior-day high is never wrong."""
    yday = now.date() - dt.timedelta(days=1)
    if not len(btc):
        return btc
    days = missing_btc_days(btc, yday)
    if not days:
        return btc
    got = {}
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
    for name, src in (("Coinbase daily", coinbase_btc_days), ("Kraken daily", kraken_btc_days)):
        if all(d in got for d in days):
            break
        try:
            cb = src(min(d for d in days if d not in got), yday)
            for d in days:
                if d not in got and d in cb:
                    got[d] = (cb[d], name)
        except Exception as e:
            out["errors"].append(f"BTC {name.split()[0]} fill failed: {e}")
    last = btc.index[-1].date()
    rows, idx, src = [], [], []
    for d in days:
        if d not in got:
            if d > last:
                break                                # after the series' end only consecutive days: never leave a gap
            continue
        rows.append(got[d][0])
        ts = pd.Timestamp(d)
        idx.append(ts.tz_localize(btc.index.tz) if btc.index.tz is not None else ts)
        src.append(f"{d} ({got[d][1]})")
    if rows:
        add = pd.DataFrame(rows, index=pd.DatetimeIndex(idx))
        btc = pd.concat([btc, add[[c for c in add.columns if c in btc.columns]]]).sort_index()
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
    return len(o.get("errors", [])) + f.get("stale", 0) + f.get("no data", 0) + f.get("gap", 0)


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
            and o.get("stats", {}).get("universe", 0) >= 800 and degraded(o) <= 5
            and not o.get("stats", {}).get("hourlyBars")     # rebuilt bars: let a later run take Yahoo's daily bars
            and not any("hourly bars" in str(x) for x in o.get("notes") or []))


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
    prev_lab = prev.get("lab") if isinstance(prev.get("lab"), dict) else {}
    lab = {"start": LAB_START, "paperOnly": True, "errors": []}     # lab errors never count as scan errors

    # Regime: S&P 500 and BTC vs their 200-day SMA (last completed daily bar)
    idx = fetch(["^GSPC", "BTC-USD"], auto_adjust=True)
    missing = [t for t in ("^GSPC", "BTC-USD") if t not in idx]
    if missing:
        sys.exit(f"regime data missing after retries: {missing}")
    ohlc = ["Open", "High", "Low", "Close"]           # a NaN volume alone must not drop a session
    spx = drop_unfinished_us_bar(clean(idx["^GSPC"].dropna(subset=ohlc)), ny_now)
    expected = last_completed_session(ny_now)
    spx_miss = missing_sessions(spx, expected)
    if spx_miss and len(spx_miss) <= MAX_REBUILD:
        # Yahoo's daily bar of the last session, or of a session inside the series, is
        # missing: build it from hourly bars
        try:
            rows = hourly_bars(["^GSPC"], spx_miss, True).get("^GSPC", {})
            for s_ in spx_miss:
                if s_ in rows:
                    spx = add_session_bar(spx, s_, rows[s_])
            if rows:
                out.setdefault("notes", []).append(
                    f"S&P 500 bar(s) for {', '.join(sorted(rows))} built from Yahoo hourly bars (daily bar missing)")
        except Exception as e:
            out["errors"].append(f"S&P 500 hourly fill failed: {e}")
    spx_holes = missing_sessions(spx, str(spx.index[-1].date())) if len(spx) else []
    btc = clean(idx["BTC-USD"].dropna(subset=ohlc))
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
        holes = spx_holes if name == "stocks" else [str(x) for x in missing_btc_days(d, d.index[-1].date())]
        if holes:
            # the series skips these days, so the 200-day average and every value after them
            # is off; readers treat the filter as uncertain when it is close to the line
            out["regime"][name]["missingSessions"] = holes
            out["errors"].append(f"{'S&P 500' if name == 'stocks' else 'BTC'} daily series is missing {', '.join(holes)}")
    session = out["regime"]["stocks"]["date"]
    out["session"] = session
    out["quotes"]["BTC"] = bar(btc)
    try:
        lab["b1"] = lab_b1_block(prev_lab, btc)
    except Exception as e:
        lab["errors"].append(f"b1: {e}")
        if prev_lab.get("b1"):
            lab["b1"] = prev_lab["b1"]
    spx_c = spx["Close"]
    spx_on = {str(i.date()): bool(x > y) for i, x, y in zip(spx_c.index, spx_c, spx_c.rolling(200).mean())}
    s7_new, s7_eval = [], set()

    def lab_scan(t, df):
        try:
            s7_new.extend(lab_s7(df, t, spx_on))
            s7_eval.add(t)
        except Exception as e:
            lab["errors"].append(f"s7 {t}: {e}")

    # BTC setup (always evaluated; the regime filter is applied downstream), unless its
    # series has a hole the second sources could not fill: then the prior-day high is unknown
    if not out["regime"]["btc"].get("missingSessions"):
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
        rebuilt, holes = {}, {}
        for b in range(0, len(tickers), 100):
            chunk = tickers[b:b + 100]
            data = fetch(chunk, auto_adjust=False)
            frames = {}
            for t in chunk:
                try:
                    df = data.get(t)
                    if df is None or df.empty:
                        continue
                    # Yahoo sometimes serves the latest bar with a NaN close for hours;
                    # such a row must count as stale, not be silently skipped by evaluate()
                    frames[t] = drop_unfinished_us_bar(clean(df.dropna(subset=["Open", "High", "Low", "Close"])), ny_now)
                except Exception as e:
                    out["errors"].append(f"{t}: {e}")
            # tickers missing up to MAX_REBUILD sessions (the last one, or holes inside the
            # series): build the missing bars from hourly bars
            need = {t: m for t, df in frames.items() for m in [missing_sessions(df, session)] if 0 < len(m) <= MAX_REBUILD}
            if need:
                try:
                    got = hourly_bars(list(need), [x for m in need.values() for x in m], False)
                    for t, rows in got.items():
                        for x in need[t]:
                            if x in rows:
                                frames[t] = add_session_bar(frames[t], x, rows[x])
                                rebuilt.setdefault(t, []).append(x)
                except Exception as e:
                    out["errors"].append(f"hourly fill failed: {e}")
            for t in chunk:
                try:
                    df = frames.get(t)
                    if df is None:
                        if not any(x.startswith(f"{t}: ") for x in out["errors"]):
                            fails["no data"] = fails.get("no data", 0) + 1
                        continue
                    if len(df):
                        out["quotes"][t] = bar(df)
                    if not len(df) or str(df.index[-1].date()) != session:
                        fails["stale"] = fails.get("stale", 0) + 1
                        continue
                    gap = missing_sessions(df, session)
                    if gap:                     # a hole shifts the prior-day high, the RSI and the averages
                        fails["gap"] = fails.get("gap", 0) + 1
                        for x in gap:
                            holes[x] = holes.get(x, 0) + 1
                        continue
                    lab_scan(t, df)
                    res, why = evaluate(df)
                    if why is None:
                        cands.append({"asset": t, "market": "US stock", **res,
                                      **({"barSource": "Yahoo hourly", "rebuiltSessions": rebuilt[t]} if t in rebuilt else {})})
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
        if rebuilt:
            out["stats"]["hourlyBars"] = len(rebuilt)
            days = sorted({x for m in rebuilt.values() for x in m})
            out.setdefault("notes", []).append(
                f"{len(rebuilt)} stock(s) had bar(s) for {', '.join(days)} built from Yahoo hourly bars (Yahoo's daily bar was missing)")
        if holes:
            out["stats"]["gapSessions"] = dict(sorted(holes.items()))
            out.setdefault("notes", []).append(
                f"{fails.get('gap', 0)} stock(s) skipped: Yahoo's daily data has no bar for "
                + ", ".join(f"{k} ({v})" for k, v in sorted(holes.items())) + " and hourly bars could not rebuild it")
        # paper lab: tickers with an open paper trade that have left the index lists
        extra = sorted({x.get("asset") for x in (prev_lab.get("s7") or {}).get("trades", [])
                        if x.get("status") in ("open", "pending")} - set(tickers) - {None})
        if extra:
            try:
                data = fetch(extra, auto_adjust=False)
                for t in extra:
                    df = data.get(t)
                    if df is None or df.empty:
                        continue
                    df = drop_unfinished_us_bar(clean(df.dropna(subset=["Open", "High", "Low", "Close"])), ny_now)
                    if len(df) and str(df.index[-1].date()) == session:
                        lab_scan(t, df)
            except Exception as e:
                lab["errors"].append(f"s7 extra tickers: {e}")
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
    try:
        lab["s7"] = lab_s7_block(prev_lab, s7_new, s7_eval, session, out["regime"]["stocks"]["open"])
    except Exception as e:
        lab["errors"].append(f"s7: {e}")
        if prev_lab.get("s7"):
            lab["s7"] = prev_lab["s7"]
    lab["errors"] = lab["errors"][:20]
    out["lab"] = lab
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
        if lab.get("b1"):                           # the BTC paper rule moves on with the BTC day
            out["lab"] = {**prev_lab, "start": LAB_START, "paperOnly": True, "b1": lab["b1"]}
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
