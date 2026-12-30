"""CryptoWatch Part 1. Cleaning and scoring use only the standard library."""
from collections import Counter
from datetime import datetime, timedelta, timezone
from statistics import median
import math
import re

START = datetime(2025, 1, 1)
END = datetime(2026, 6, 30)
SEED = 42
UNIT_LIMIT = 20
NEAR_MINUTES = 15
BOT_AGE = 60
BOT_FOLLOWERS = 150

def load_table(path, name, max_rows=None):
    import pandas as pd
    from pathlib import Path
    df = pd.read_csv(Path(path) / name, dtype=str, keep_default_na=False, nrows=max_rows)
    records = df.to_dict("records")
    print(f"{name}: {len(records):,} rows")
    return records

def symbol(value):
    return str(value).strip().upper().removesuffix("-USD")

def parse_date(value):
    # Slash dates are assumed US month/day/year. Check the LMS dictionary.
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(str(value).strip(), fmt)
        except (ValueError, TypeError):
            pass
    return None

def parse_timestamp(value):
    text = str(value).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        dt = None
        for fmt in ("%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%Y-%m-%d %H:%M"):
            try:
                dt = datetime.strptime(text, fmt)
                break
            except ValueError:
                pass
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)

def mentions(value, coins):
    return sorted({symbol(t.strip().lstrip("$")) for t in re.split(r"[,;]", str(value))}
                  & set(coins))

def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None

def engagement(value):
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMB]?)\s*", str(value), re.I)
    if not match:
        return None
    return float(match[1]) * {"": 1, "K": 1000, "M": 1000000, "B": 1000000000}[match[2].upper()]

def tokenize(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[^\w\s\x00-\x7f]", str(text).lower())

def score_text(text, lexicon, modifiers):
    tokens = tokenize(text)
    total, hits = 0.0, 0
    for i, token in enumerate(tokens):
        if token not in lexicon:
            continue
        value = lexicon[token]
        if i and tokens[i-1] in modifiers:
            kind, factor = modifiers[tokens[i-1]]
            if kind in ("intensifier", "dampener"):
                value *= factor
        if any(t in modifiers and modifiers[t][0] == "negator"
               for t in tokens[max(0, i-2):i]):
            value = -value
        total += value
        hits += 1
    return total, hits

def label_from_total(total):
    if total >= 1:
        return "positive"
    elif total <= -1:
        return "negative"
    return "neutral"

def compound(total):
    return total / (abs(total) + 3)

def clean_prices_core(records, coins):
    audit = Counter()
    unique = {}
    for row in records:
        s, d = symbol(row.get("symbol", "")), parse_date(row.get("date", ""))
        if s != row.get("symbol"):
            audit["symbol_normalised"] += 1
        if d is None:
            audit["bad_date"] += 1
            continue
        if s not in coins:
            audit["unknown_symbol"] += 1
            continue
        key = (s, d)
        if key in unique:
            audit["duplicate_price"] += 1
        unique[key] = row
    parsed = {}
    for (s, d), row in unique.items():
        r = {"symbol": s, "trade_date": d}
        for field in ("open", "high", "low", "close", "volume_usd"):
            r[field] = number(row.get(field))
            if r[field] is None:
                audit["bad_" + field] += 1
        if any(r[k] is None for k in ("open", "high", "low", "close")):
            audit["invalid_ohlc"] += 1
            continue
        parsed[s, d] = r
    med = {s: median([r["close"] for (coin, _), r in parsed.items() if coin == s])
           for s in coins if any(coin == s for coin, _ in parsed)}
    previous, cleaned = {}, []
    for (s, d), r in sorted(parsed.items()):
        m, close = med[s], r["close"]
        if close <= 0 or m <= 0:
            audit["invalid_close"] += 1
            continue
        if close > UNIT_LIMIT*m or close < m/UNIT_LIMIT:
            factor = next((f for f in (100, 1000, .01, .001) if .3*m <= close*f <= 3*m), None)
            if factor is None:
                audit["unit_dropped"] += 1
                continue
            for field in ("open", "high", "low", "close"):
                r[field] *= factor
            audit["unit_fixed"] += 1
        if r["high"] < r["low"]:
            r["high"], r["low"] = r["low"], r["high"]
            audit["swapped"] += 1
        stale = s in previous and previous[s] == r["close"]
        previous[s] = r["close"]
        if stale or r["volume_usd"] == 0:
            audit["stale"] += 1
            continue
        r["day_no"] = (d-START).days
        cleaned.append(r)
    audit["clean"] = len(cleaned)
    return cleaned, audit

def clean_posts_core(records, coins):
    audit, seen, recent, parsed, cleaned = Counter(), set(), {}, [], []
    for row in records:
        pid = str(row.get("post_id", "")).strip()
        if not pid or pid in seen:
            audit["duplicate_or_blank_id"] += 1
            continue
        seen.add(pid)
        ts = parse_timestamp(row.get("timestamp_utc"))
        if ts is None:
            audit["bad_timestamp"] += 1
            continue
        coins_found = mentions(row.get("coin_mentions", ""), coins)
        text = str(row.get("text", ""))
        parsed.append((ts, pid, coins_found, text, row))
    for ts, pid, cs, text, row in sorted(parsed, key=lambda x: x[0]):
        key = (" ".join(text.lower().split()), tuple(cs))
        duplicate = key in recent and ts-recent[key] <= timedelta(minutes=NEAR_MINUTES)
        recent[key] = ts
        if duplicate:
            audit["near_duplicate"] += 1
            continue
        age, followers = number(row.get("account_age_days")), number(row.get("followers"))
        if age is None:
            audit["bad_account_age"] += 1
        if followers is None:
            audit["bad_followers"] += 1
        engagement_value = engagement(row.get("engagement"))
        if engagement_value is None:
            audit["bad_or_blank_engagement"] += 1
        cleaned.append(dict(post_id=pid, timestamp=ts, coins=cs, text=text,
            source=str(row.get("source", "")).strip().lower(),
            language=str(row.get("language", "")).strip().lower(),
            engagement=engagement_value, author_handle=str(row.get("author_handle", "")).strip(),
            is_bot=age is not None and followers is not None and age<BOT_AGE and followers<BOT_FOLLOWERS))
    audit["clean"] = len(cleaned)
    return cleaned, audit

def missing_days(prices, coins):
    expected = {START+timedelta(days=i) for i in range((END-START).days+1)}
    present = {s:set() for s in coins}
    for row in prices:
        present[row["symbol"]].add(row["trade_date"])
    summary = {}
    for s in coins:
        missing = expected-present[s]
        dates = sorted(missing)
        i = longest = 0
        while i < len(dates):
            run = 1
            while i+run < len(dates) and dates[i+run]-dates[i+run-1] == timedelta(days=1):
                run += 1
            longest = max(longest, run)
            i += run
        summary[s] = {"missing":len(missing), "longest_run":longest}
    print("Missing days:", summary)
    print("Days with all coins:", len(set.intersection(expected, *present.values())))
    return summary

def test_scorer():
    lex = {"good":2, "bad":-2, "great":3}
    mods = {"not":("negator",1), "very":("intensifier",2), "slightly":("dampener",.5)}
    for text, expected in [("The market looks good.","positive"),
        ("The news is bad.","negative"),("The market is not good.","negative"),
        ("The report is very great.","positive"),("The outlook is slightly bad.","negative"),
        ("The ordinary market opened today.","neutral"),("","neutral"),
        ("very","neutral"),("The result was good and bad.","neutral"),
        ("The market is not very good.","negative")]:
        assert label_from_total(score_text(text,lex,mods)[0]) == expected
    assert score_text("not very good",lex,mods) == (-4,1)

def extend_lexicon(posts, lexicon, modifiers, coins):
    stop = set("the a an and or to of is in it for on this that with my i we are be as at".split())
    unknown = Counter()
    for p in posts:
        if p["language"] == "en" and score_text(p["text"],lexicon,modifiers)[1] == 0:
            unknown.update(t for t in tokenize(p["text"])
                           if t not in stop and t.upper() not in coins and t not in modifiers)
    return unknown

# Candidate scores are subjective. Only add candidates observed in no-hit posts.
CANDIDATES = {"rekt":-3, "ngmi":-2, "wagmi":2, "mooning":3, "moon":2,
              "fud":-2, "fomo":1, "pump":2, "dump":-2, "bullish":2,
              "bearish":-2, "hodl":1, "rugpull":-3, "scammy":-3,
              "🚀":3, "🔥":2, "💎":2, "💀":-2, "📉":-2, "📈":2}

def add_observed_candidates(unknown, starter, manual=None):
    result = dict(starter)
    added = {}
    for token, count in unknown.most_common():
        if token in CANDIDATES and token not in result:
            added[token] = CANDIDATES[token]
    result.update(added)
    if manual:
        result.update(manual)
    return result, added
