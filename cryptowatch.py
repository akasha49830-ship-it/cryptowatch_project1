"""CryptoWatch offline starter pipeline. Put the five supplied CSVs in data/."""
from collections import Counter
from datetime import datetime, timedelta, timezone
from statistics import median
import math
from pathlib import Path
import argparse
import re
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

START = pd.Timestamp("2025-01-01")
END = pd.Timestamp("2026-06-30")
SEED = 42
MIN_POSTS = 3
DAY = pd.Timedelta(days=1)


def load_table(path, name, max_rows=None):
    df = pd.read_csv(Path(path) / name, dtype=str, keep_default_na=False,
                     nrows=max_rows)
    records = df.to_dict("records")
    print(f"{name}: {len(records)} rows")
    return records


def symbol(value):
    return str(value).strip().upper().removesuffix("-USD")


def parse_date(value):
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(value.strip(), fmt)
        except (ValueError, TypeError):
            pass
    return None


def mentions(value, coins):
    tokens = re.split(r"[,;]", str(value))
    return sorted({symbol(t.strip().lstrip("$")) for t in tokens}
                  & set(coins))


def engagement(value):
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMB]?)\s*",
                         str(value), flags=re.I)
    if not match:
        return np.nan
    return float(match[1]) * {"": 1, "K": 1000, "M": 1000000,
                              "B": 1000000000}[match[2].upper()]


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


def test_scorer():
    lex = {"good": 2, "bad": -2, "great": 3}
    mods = {"not": ("negator", 1), "very": ("intensifier", 2),
            "slightly": ("dampener", .5)}
    cases = [("good", "positive"), ("bad", "negative"),
             ("not good", "negative"), ("never good", "positive"),
             ("very great", "positive"), ("slightly bad", "negative"),
             ("ordinary market", "neutral"), ("", "neutral"),
             ("very", "neutral"), ("good bad", "neutral")]
    for text, expected in cases:
        assert label_from_total(score_text(text, lex, mods)[0]) == expected
    assert score_text("very great", lex, mods) == (6, 1)
    assert score_text("not good", lex, mods) == (-2, 1)


def missing_days(prices, coins):
    expected = {START.to_pydatetime() + timedelta(days=i)
                for i in range((END - START).days + 1)}
    present = {s: set() for s in coins}
    for row in prices:
        present[row["symbol"]].add(row["trade_date"])
    summary = {}
    for s in coins:
        missing = expected - present[s]
        longest = run = 0
        for date in sorted(expected):
            if date in missing:
                run += 1
                longest = max(longest, run)
            else:
                run = 0
        summary[s] = {"missing": len(missing), "longest_run": longest}
    print("Missing days:", summary)
    print("Days with all coins:", len(set.intersection(expected, *present.values())))
    return summary


def clean_prices_core(records, coins):
    counts = Counter()
    unique = {}
    for row in records:
        s = symbol(row["symbol"])
        d = parse_date(row["date"])
        if d is None:
            counts["bad_date"] += 1
            continue
        if s not in coins:
            counts["unknown_symbol"] += 1
            continue
        r = {"symbol": s, "trade_date": d}
        valid = True
        for field in ("open", "high", "low", "close", "volume_usd"):
            try:
                r[field] = float(row[field])
                if not math.isfinite(r[field]):
                    raise ValueError()
            except (ValueError, TypeError):
                counts["bad_" + field] += 1
                if field == "volume_usd":
                    r[field] = float("nan")
                else:
                    valid = False
        if not valid:
            continue
        key = (s, d)
        if key in unique:
            counts["duplicates"] += 1
        unique[key] = r
    medians = {}
    for s in coins:
        values = [r["close"] for (c, _), r in unique.items() if c == s]
        medians[s] = median(values) if values else float("nan")
    previous, cleaned = {}, []
    for (s, d), r in sorted(unique.items()):
        med = medians[s]
        close = r["close"]
        if close <= 0 or not med > 0:
            counts["invalid_close"] += 1
            continue
        if close > 20 * med or close < med / 20:
            scale = next((f for f in (100, 1000, .01, .001)
                          if .3 * med <= close * f <= 3 * med), None)
            if scale is None:
                counts["unit_dropped"] += 1
                continue
            for field in ("open", "high", "low", "close"):
                r[field] *= scale
            counts["unit_fixed"] += 1
        if r["high"] < r["low"]:
            r["high"], r["low"] = r["low"], r["high"]
            counts["swapped"] += 1
        stale = s in previous and r["close"] == previous[s]
        previous[s] = r["close"]
        if stale or r["volume_usd"] == 0:
            counts["stale"] += 1
            continue
        r["day_no"] = (d - START.to_pydatetime()).days
        cleaned.append(r)
    counts["clean"] = len(cleaned)
    return cleaned, counts


def clean_posts_core(records, coins):
    counts, seen_ids, recent, cleaned = Counter(), set(), {}, []
    parsed = []
    for row in records:
        pid = row["post_id"].strip()
        if pid in seen_ids:
            counts["duplicate_id"] += 1
            continue
        seen_ids.add(pid)
        try:
            value = row["timestamp_utc"].strip().replace("Z", "+00:00")
            try:
                ts = datetime.fromisoformat(value)
            except ValueError:
                ts = None
                for fmt in ("%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S",
                            "%Y-%m-%d %H:%M"):
                    try:
                        ts = datetime.strptime(value, fmt)
                        break
                    except ValueError:
                        pass
                if ts is None:
                    raise ValueError("Unrecognized timestamp")
            ts = ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
        except (ValueError, TypeError):
            counts["bad_timestamp"] += 1
            continue
        cs = mentions(row["coin_mentions"], coins)
        text = " ".join(row["text"].lower().split())
        parsed.append((ts, pid, cs, text, row))
    for ts, pid, cs, text, row in sorted(parsed, key=lambda x: x[0]):
        key = (text, tuple(cs))
        if key in recent and ts - recent[key] <= timedelta(minutes=15):
            counts["near_duplicate"] += 1
            recent[key] = ts
            continue
        recent[key] = ts
        try:
            followers = float(row["followers"])
            age = float(row["account_age_days"])
        except ValueError:
            followers, age = float("nan"), float("nan")
            counts["bad_account"] += 1
        cleaned.append(dict(post_id=pid, timestamp=ts, coins=cs, text=row["text"],
                            source=row["source"].strip().lower(),
                            language=row["language"].strip().lower(),
                            engagement=engagement(row["engagement"]),
                            author_handle=row["author_handle"].strip(),
                            is_bot=age < 60 and followers < 150))
    counts["clean"] = len(cleaned)
    return cleaned, counts


def extend_lexicon(posts, lexicon, modifiers, coins):
    stop = set("the a an and or to of is in it for on this that with my i we are be as at".split())
    unknown = Counter()
    for p in posts:
        if p["language"] == "en" and score_text(p["text"], lexicon, modifiers)[1] == 0:
            unknown.update(t for t in tokenize(p["text"])
                           if t not in stop and t.upper() not in coins
                           and t not in modifiers)
    print("Unknown tokens:", unknown.most_common(40))
    return unknown


def clean_posts_vector(raw, coins, return_audit=False):
    p = raw.copy()
    p["post_id"] = p.post_id.str.strip()
    n = len(p)
    p = p[p.post_id.ne("")].drop_duplicates("post_id", keep="first")
    audit = {"duplicate_or_blank_id": n-len(p)}
    text = p.timestamp_utc.str.strip().str.replace("Z", "+00:00", regex=False)
    ts = pd.to_datetime(text, format="ISO8601", utc=True, errors="coerce")
    for fmt in ("%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%Y-%m-%d %H:%M"):
        ts = ts.fillna(pd.to_datetime(text, format=fmt, utc=True, errors="coerce"))
    p["timestamp"] = ts
    audit["bad_timestamp"] = int(p.timestamp.isna().sum())
    p = p[p.timestamp.notna()].copy()
    p["coins"] = p.coin_mentions.map(lambda x: mentions(x, coins))
    p["coin_key"] = p.coins.map(tuple)
    p["text_key"] = p.text.str.lower().str.split().str.join(" ")
    p = p.sort_values("timestamp", kind="stable")
    gap = p.groupby(["text_key", "coin_key"]).timestamp.diff()
    audit["near_duplicate"] = int(gap.le(pd.Timedelta(minutes=15)).sum())
    p = p[~gap.le(pd.Timedelta(minutes=15))].copy()
    p["source"] = p.source.str.strip().str.lower()
    p["language"] = p.language.str.strip().str.lower()
    p["author_handle"] = p.author_handle.str.strip()
    p["engagement"] = p.engagement.map(engagement)
    p["is_bot"] = (pd.to_numeric(p.account_age_days, errors="coerce").lt(60)
                   & pd.to_numeric(p.followers, errors="coerce").lt(150))
    audit["clean"] = len(p)
    p = p[["post_id", "timestamp", "coins", "text", "source", "language",
           "engagement", "author_handle", "is_bot"]]
    return (p, audit) if return_audit else p


def export_tidy(prices, daily, exploded, coin_records, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    c = pd.DataFrame(coin_records)[["symbol", "name", "category"]].copy()
    c["symbol"] = c.symbol.map(symbol)
    c.to_csv(out / "coins.csv", index=False)
    prices[["symbol", "trade_date", "day_no", "open", "high", "low", "close",
            "volume_usd"]].to_csv(out / "prices_daily.csv", index=False)
    d = daily.copy()
    d["day_no"] = (d.trade_date - START).dt.days
    d[["symbol", "trade_date", "day_no", "n_posts", "avg_score", "pos_share",
       "neg_share", "n_posts_all", "avg_score_all"]].to_csv(out / "daily_sentiment.csv", index=False)
    e = exploded.copy()
    e["post_date"] = e.timestamp.dt.strftime("%Y-%m-%d")
    e["post_hour"] = e.timestamp.dt.hour
    e[["post_id", "symbol", "post_date", "post_hour", "source", "is_bot",
       "raw_score", "compound", "label"]].to_csv(out / "posts_scored.csv", index=False)


def clean_prices_vector(raw, coins, return_audit=False):
    p = raw.copy()
    p["symbol"] = p["symbol"].map(symbol)
    p["trade_date"] = pd.to_datetime(p["date"].map(parse_date))
    fields = ["open", "high", "low", "close", "volume_usd"]
    audit = {}
    p = p[p.symbol.isin(coins) & p.trade_date.notna()]
    audit["duplicate_price"] = int(p.duplicated(["symbol", "trade_date"]).sum())
    p = p.drop_duplicates(["symbol", "trade_date"], keep="last")
    p[fields] = p[fields].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    p = p.dropna(subset=fields[:4])
    p = p.sort_values(["symbol", "trade_date"]).copy()
    med = p.groupby("symbol")["close"].transform("median")
    error = (p.close > 0) & (med > 0) & ((p.close > 20 * med) | (p.close < med / 20))
    fixed = pd.Series(False, index=p.index)
    for factor in (100, 1000, .01, .001):
        mask = error & ~fixed & (p.close * factor >= .3 * med) & (p.close * factor <= 3 * med)
        p.loc[mask, ["open", "high", "low", "close"]] *= factor
        fixed |= mask
    audit["unit_fixed"] = int(fixed.sum())
    audit["unit_dropped"] = int((error & ~fixed).sum())
    p = p[(~error | fixed) & (p.close > 0) & (med > 0)].copy()
    swap = p.high < p.low
    audit["swapped"] = int(swap.sum())
    p.loc[swap, ["high", "low"]] = p.loc[swap, ["low", "high"]].to_numpy()
    stale = p.close.eq(p.groupby("symbol").close.shift()) | p.volume_usd.eq(0)
    audit["stale"] = int(stale.sum())
    p = p[~stale].copy()
    p["day_no"] = (p.trade_date - START).dt.days
    audit["clean"] = len(p)
    return (p, audit) if return_audit else p


def build_panel(prices, posts, coins):
    grid = pd.MultiIndex.from_product([sorted(coins), pd.date_range(START, END)],
             names=["symbol", "trade_date"]).to_frame(index=False)
    panel = grid.merge(prices, how="left", on=["symbol", "trade_date"],
                       validate="one_to_one", indicator=True)
    panel["day_no"] = (panel.trade_date - START).dt.days
    panel = panel.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    g = panel.groupby("symbol")
    prev = g.close.shift()
    panel["ret"] = np.log(panel.close / prev)
    panel["ret_next"] = panel.groupby("symbol").ret.shift(-1)
    for n in (7, 30):
        panel[f"vol_{n}"] = panel.groupby("symbol").ret.transform(
            lambda x: x.rolling(n, min_periods=n).std())
    english = posts[posts.language.eq("en")].copy()
    market = english.loc[~english.is_bot].copy()
    market["trade_date"] = market.timestamp.dt.tz_localize(None).dt.normalize()
    market = market.groupby("trade_date", as_index=False).agg(
        market_n_posts=("compound", "size"), market_score=("compound", "mean"))
    exploded = english.explode("coins").rename(columns={"coins": "symbol"})
    exploded = exploded[exploded.symbol.notna()].copy()
    exploded["trade_date"] = exploded.timestamp.dt.tz_localize(None).dt.normalize()
    human = exploded[~exploded.is_bot].copy()
    human["pos"] = human.label.eq("positive").astype(int)
    human["neg"] = human.label.eq("negative").astype(int)
    human["early"] = human.compound.where(human.timestamp.dt.hour < 12)
    human["late"] = human.compound.where(human.timestamp.dt.hour >= 12)
    keys = ["symbol", "trade_date"]
    daily = human.groupby(keys, as_index=False).agg(
        n_posts=("compound", "size"), avg_score=("compound", "mean"),
        pos_share=("pos", "mean"), neg_share=("neg", "mean"),
        early_score=("early", "mean"), late_score=("late", "mean"))
    allposts = exploded.groupby(keys, as_index=False).agg(
        n_posts_all=("compound", "size"), avg_score_all=("compound", "mean"))
    daily = daily.merge(allposts, on=keys, how="left", validate="one_to_one")
    panel = panel.merge(daily, on=keys, how="left", validate="one_to_one")
    panel = panel.merge(market, on="trade_date", how="left", validate="many_to_one")
    panel["sent"] = panel.avg_score.where(panel.n_posts >= MIN_POSTS)
    g = panel.groupby("symbol")
    for n in (1, 2):
        panel[f"sent_lag{n}"] = g.sent.shift(n)
    panel["ret_lag1"] = g.ret.shift()
    panel["sent_change"] = panel.sent - g.sent.shift()
    panel["sent_ma7"] = g.sent.transform(lambda x: x.rolling(7, min_periods=3).mean())
    panel["ret_next3"] = sum(g.ret.shift(-i) for i in (1, 2, 3))
    panel["up_next"] = np.where(panel.ret_next.notna(), (panel.ret_next > 0).astype(float), np.nan)
    def regime(x):
        if x.nunique() < 3:
            return pd.Series(None, index=x.index, dtype=object)
        bins = pd.qcut(x, 3, labels=False, duplicates="drop")
        return bins.map({0: "calm", 1: "normal", 2: "turbulent"})
    panel["regime"] = panel.groupby("symbol").vol_30.transform(regime)
    assert panel.sent_lag1.equals(panel.groupby("symbol").sent.shift())
    assert panel.groupby("symbol").trade_date.diff().dropna().eq(DAY).all()
    return panel, daily, exploded


def correlation(frame, x="sent", y="ret_next"):
    a = frame[[x, y]].dropna()
    return a[x].corr(a[y]) if len(a) > 2 and a[x].nunique() > 1 and a[y].nunique() > 1 else np.nan


def numpy_report(panel, out):
    returns = panel.pivot(index="trade_date", columns="symbol", values="ret")
    a = returns.to_numpy(dtype=float)
    flat = a[np.isfinite(a)]
    z = (flat - flat.mean()) / flat.std() if flat.size and flat.std() else np.array([])
    prices = panel.pivot(index="trade_date", columns="symbol", values="close")
    p = prices.to_numpy(dtype=float)
    index = p / prices.bfill().iloc[0].to_numpy(dtype=float) * 100
    # Carry the running peak across missing observations without inventing prices.
    peak = np.maximum.accumulate(np.where(np.isfinite(p), p, -np.inf), axis=0)
    drawdown = np.where(np.isfinite(p), p / peak - 1, np.nan)
    complete = a[np.isfinite(a).all(axis=1)]
    corr = np.corrcoef(complete.T) if len(complete) > 2 else None
    report = {"shape": str(a.shape), "dtype": str(a.dtype),
              "percentiles": str(np.percentile(flat, [1, 5, 50, 95, 99])) if flat.size else "NA",
              "z_over_4": int((np.abs(z) > 4).sum()),
              "max_drawdown": str(dict(zip(prices.columns, np.nanmin(drawdown, axis=0)))),
              "mean_pairwise_corr": float(corr[np.triu_indices(len(corr), 1)].mean()) if corr is not None and len(corr)>1 else np.nan}
    pd.Series(report).to_csv(out / "numpy_report.csv", header=["value"])
    pd.DataFrame(index, index=prices.index, columns=prices.columns).to_csv(out / "price_index.csv")


def sensitivity_report(panel, posts, prices, coins, starter, mods, out):
    original = posts.copy()
    scores = original.text.map(lambda t: score_text(t, starter, mods)[0])
    original["raw_score"] = scores
    original["compound"] = scores.map(compound)
    original["label"] = scores.map(label_from_total)
    starter_panel, _, _ = build_panel(prices, original, coins)
    variants = {"extended, humans, >=3": panel.sent,
                "starter, humans, >=3": starter_panel.sent,
                "extended, all, >=3": panel.avg_score_all.where(panel.n_posts_all >= 3),
                "extended, humans, >=5": panel.avg_score.where(panel.n_posts >= 5)}
    rows = []
    for name, s in variants.items():
        t = panel.copy()
        t["variant"] = s
        rows.append({"variant": name, "lead": correlation(t, "variant", "ret_next"),
                     "same_day": correlation(t, "variant", "ret"),
                     "n_lead": len(t.dropna(subset=["variant", "ret_next"]))})
    result = pd.DataFrame(rows).set_index("variant")
    result.to_csv(out / "sensitivity.csv")
    result[["lead", "same_day"]].plot.bar(title="Correlation sensitivity")
    plt.tight_layout()
    plt.savefig(out / "sensitivity.png", dpi=140)
    plt.close()
    return result


def eda_report(panel, out):
    panel.isna().mean().mul(100).to_csv(out / "missing_percent.csv", header=["percent"])
    sample = panel.dropna(subset=["sent", "ret", "ret_next"])
    q1, q3 = panel.ret.quantile([.25, .75])
    iqr = q3 - q1
    outliers = ((panel.ret < q1 - 1.5 * iqr) | (panel.ret > q3 + 1.5 * iqr)).sum()
    rows = {"modelling_rows": len(sample), "return_iqr_outliers": int(outliers),
            "sent_skew": panel.sent.skew(), "return_skew": panel.ret.skew()}
    for col in ("early_score", "late_score"):
        # Require a trusted full-day sample for comparability.
        t = panel[panel.sent.notna()]
        rows[col + "_same"] = correlation(t, col, "ret")
        rows[col + "_next"] = correlation(t, col, "ret_next")
    pd.Series(rows).to_csv(out / "eda_report.csv", header=["value"])
    regimes = []
    for name, g in panel.groupby("regime", observed=True):
        regimes.append({"regime": name, "n": len(g.dropna(subset=["sent", "ret_next"])),
                        "lead_corr": correlation(g)})
    pd.DataFrame(regimes).to_csv(out / "regimes.csv", index=False)
    rolling = []
    for date in panel.trade_date.unique():
        window = panel[(panel.trade_date > date - pd.Timedelta(days=90)) &
                       (panel.trade_date <= date)]
        rolling.append((date, correlation(window)))
    r = pd.DataFrame(rolling, columns=["date", "corr"]).set_index("date")
    r.to_csv(out / "rolling90.csv")
    r["corr"].plot(title="Trailing 90-day lead correlation")
    plt.ylabel("Correlation")
    plt.tight_layout()
    plt.savefig(out / "rolling90.png", dpi=140)
    plt.close()
    rng = np.random.default_rng(SEED)
    intervals = []
    for symbol_name, g in panel.groupby("symbol"):
        ci, _ = uncertainty(g, rng)
        intervals.append((symbol_name, correlation(g), *ci))
    ci = pd.DataFrame(intervals, columns=["symbol", "corr", "lower", "upper"])
    ci.to_csv(out / "coin_intervals.csv", index=False)
    fig, ax = plt.subplots()
    ax.vlines(ci.symbol, ci.lower, ci.upper)
    ax.scatter(ci.symbol, ci["corr"])
    ax.set(title="Lead correlation with date-bootstrap intervals", ylabel="Correlation")
    fig.tight_layout()
    fig.savefig(out / "coin_intervals.png", dpi=140)
    plt.close(fig)


def uncertainty(panel, rng):
    sample = panel.dropna(subset=["sent", "ret_next"]).copy()
    sample["x"] = sample.sent
    sample["y"] = sample.ret_next
    sample["xx"] = sample.x ** 2
    sample["yy"] = sample.y ** 2
    sample["xy"] = sample.x * sample.y
    sample["n"] = 1
    moments = sample.groupby("trade_date")[["n", "x", "y", "xx", "yy", "xy"]].sum().to_numpy()
    if len(moments) < 3:
        return (np.nan, np.nan), np.nan
    def from_moments(a):
        n, x, y, xx, yy, xy = a
        den = (xx - x*x/n) * (yy - y*y/n)
        return (xy - x*y/n) / np.sqrt(den) if den > 0 else np.nan
    boot, perm = [], []
    observed = correlation(sample)
    if not np.isfinite(observed):
        return (np.nan, np.nan), np.nan
    x = sample.sent.to_numpy()
    y = sample.ret_next.to_numpy()
    groups = list(sample.groupby("symbol").indices.values())
    yc = y - y.mean()
    xc = x - x.mean()
    denominator = np.sqrt(np.dot(xc, xc) * np.dot(yc, yc))
    for _ in range(2000):
        draw = moments[rng.integers(len(moments), size=len(moments))].sum(axis=0)
        boot.append(from_moments(draw))
        shuffled = x.copy()
        for idx in groups:
            shuffled[idx] = rng.permutation(x[idx])
        perm.append(np.dot(shuffled - shuffled.mean(), yc) / denominator if denominator else np.nan)
    p = (1 + np.sum(np.abs(perm) >= abs(observed))) / 2001
    return tuple(np.nanpercentile(boot, [2.5, 97.5])), p


def charts(panel, posts, out):
    sns.set_theme(style="whitegrid")
    def save(name):
        ax = plt.gca()
        if not ax.get_xlabel():
            ax.set_xlabel("Coin" if name == "04_returns" else
                          "Sentiment" if name == "06_scatter" else
                          "Return offset" if name == "09_heatmap" else "Date")
        if not ax.get_ylabel():
            ax.set_ylabel("Log return" if name in ("04_returns", "06_scatter") else
                          "Coin" if name == "09_heatmap" else "Count")
        plt.tight_layout()
        plt.savefig(out / (name + ".png"), dpi=140)
        plt.close()
    prices = panel.pivot(index="trade_date", columns="symbol", values="close")
    (prices / prices.bfill().iloc[0] * 100).plot(title="Prices rebased to 100")
    plt.ylabel("Index"); save("01_prices")
    p = posts.copy()
    p["date"] = p.timestamp.dt.date
    p.groupby(["date", "is_bot"]).size().unstack().plot(title="Daily post volume")
    plt.ylabel("Posts"); save("02_volume")
    p.groupby([p.timestamp.dt.hour, "is_bot"]).size().unstack().plot(title="Posts by UTC hour")
    plt.xlabel("UTC hour"); plt.ylabel("Posts"); save("03_hour")
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=panel, x="symbol", y="ret")
    plt.title("Daily log returns by coin"); save("04_returns")
    panel.sent.hist(bins=30)
    plt.title("Trusted daily sentiment"); plt.xlabel("Compound"); save("05_sentiment")
    plt.figure()
    sns.scatterplot(data=panel, x="sent", y="ret_next", alpha=.3)
    plt.title("Sentiment and next-day return"); save("06_scatter")
    q = panel.dropna(subset=["sent", "ret_next"]).copy()
    if q.sent.nunique() >= 5:
        q["quintile"] = pd.qcut(q.sent.rank(method="first"), 5, labels=False) + 1
        (q.groupby("quintile").ret_next.mean() * 10000).plot.bar(title="Next-day return by sentiment quintile")
        plt.ylabel("Basis points"); save("07_quintiles")
    lags = []
    for k in range(-7, 8):
        temp = panel.copy()
        temp["shifted"] = temp.groupby("symbol").ret.shift(-k)
        lags.append(correlation(temp, "sent", "shifted"))
    pd.Series(lags, index=range(-7, 8)).plot(marker="o", title="Pooled lag correlation")
    plt.xlabel("Return offset in days"); plt.ylabel("Correlation"); save("08_lags")
    heat = {}
    for k in range(-3, 4):
        temp = panel.copy()
        temp["shifted"] = temp.groupby("symbol").ret.shift(-k)
        heat[k] = temp.groupby("symbol").apply(lambda x: correlation(x, "sent", "shifted"))
    plt.figure(figsize=(8, 5))
    sns.heatmap(pd.DataFrame(heat), center=0, cmap="coolwarm", annot=True, fmt=".2f")
    plt.title("Correlation by coin and return offset"); save("09_heatmap")


def sql_analysis(coins, prices, daily, exploded, panel, out, categories=None):
    con = sqlite3.connect(out / "cryptowatch.sqlite")
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript("""
    DROP TABLE IF EXISTS posts_scored;
    DROP TABLE IF EXISTS daily_sentiment;
    DROP TABLE IF EXISTS prices_daily;
    DROP TABLE IF EXISTS coins;
    CREATE TABLE coins(symbol TEXT PRIMARY KEY, name TEXT NOT NULL, category TEXT);
    CREATE TABLE prices_daily(symbol TEXT NOT NULL REFERENCES coins(symbol),
      trade_date TEXT NOT NULL, day_no INTEGER NOT NULL, open_price REAL,
      high_price REAL, low_price REAL, close_price REAL, volume_usd REAL,
      PRIMARY KEY(symbol, day_no));
    CREATE TABLE daily_sentiment(symbol TEXT NOT NULL REFERENCES coins(symbol),
      trade_date TEXT NOT NULL, day_no INTEGER NOT NULL, n_posts INTEGER,
      avg_score REAL, pos_share REAL, neg_share REAL, n_posts_all INTEGER,
      avg_score_all REAL, PRIMARY KEY(symbol, day_no));
    CREATE TABLE posts_scored(post_id TEXT NOT NULL, symbol TEXT NOT NULL REFERENCES coins(symbol),
      post_date TEXT, post_hour INTEGER, source TEXT, is_bot INTEGER,
      raw_score REAL, compound REAL, label TEXT, PRIMARY KEY(post_id, symbol));
    """)
    pd.DataFrame([dict(symbol=s, name=v, category=(categories or {}).get(s, "")) for s, v in coins.items()]).to_sql(
        "coins", con, if_exists="append", index=False)
    p = prices.rename(columns={"open": "open_price", "high": "high_price",
                                "low": "low_price", "close": "close_price"}).copy()
    p.trade_date = p.trade_date.dt.strftime("%Y-%m-%d")
    p[["symbol","trade_date","day_no","open_price","high_price","low_price","close_price","volume_usd"]].to_sql(
        "prices_daily", con, if_exists="append", index=False)
    d = daily.copy()
    d["day_no"] = (d.trade_date - START).dt.days
    d.trade_date = d.trade_date.dt.strftime("%Y-%m-%d")
    d[["symbol","trade_date","day_no","n_posts","avg_score","pos_share","neg_share",
       "n_posts_all","avg_score_all"]].to_sql("daily_sentiment", con, if_exists="append", index=False)
    e = exploded.copy()
    e["post_date"] = e.timestamp.dt.strftime("%Y-%m-%d")
    e["post_hour"] = e.timestamp.dt.hour
    e[["post_id","symbol","post_date","post_hour","source","is_bot","raw_score",
       "compound","label"]].to_sql("posts_scored", con, if_exists="append", index=False)
    central = """
    WITH pairs AS (
      SELECT s.symbol, s.day_no, s.avg_score AS sent,
       LN(p1.close_price / p0.close_price) AS ret_next,
       LN(p0.close_price / pm.close_price) AS ret
      FROM daily_sentiment s
      JOIN prices_daily p0 ON p0.symbol=s.symbol AND p0.day_no=s.day_no
      JOIN prices_daily p1 ON p1.symbol=s.symbol AND p1.day_no=s.day_no+1
      JOIN prices_daily pm ON pm.symbol=s.symbol AND pm.day_no=s.day_no-1
      WHERE s.n_posts >= 3 AND p0.close_price>0 AND p1.close_price>0 AND pm.close_price>0
    )
    """
    # SQLite supplies LN on standard Python builds. Register a fallback.
    con.create_function("LN", 1, lambda x: float(np.log(x)) if x and x > 0 else None)
    queries = {
      "counts": """SELECT 'coins' AS name, COUNT(*) AS n FROM coins
        UNION ALL SELECT 'prices_daily', COUNT(*) FROM prices_daily
        UNION ALL SELECT 'daily_sentiment', COUNT(*) FROM daily_sentiment
        UNION ALL SELECT 'posts_scored', COUNT(*) FROM posts_scored""",
      "coins": "SELECT DISTINCT category FROM coins WHERE category <> '' ORDER BY category LIMIT 10",
      "sources": "SELECT source, COUNT(*) AS n, AVG(compound) AS mood FROM posts_scored GROUP BY source HAVING COUNT(*) >= 3",
      "trusted": "SELECT symbol, COUNT(*) AS n FROM daily_sentiment WHERE n_posts>=3 GROUP BY symbol HAVING COUNT(*)>=3",
      "inner_join": "SELECT p.symbol, p.trade_date, s.avg_score FROM prices_daily p INNER JOIN daily_sentiment s ON p.symbol=s.symbol AND p.day_no=s.day_no LIMIT 10",
      "left_join": "SELECT p.symbol, p.trade_date, s.avg_score FROM prices_daily p LEFT JOIN daily_sentiment s ON p.symbol=s.symbol AND p.day_no=s.day_no LIMIT 10",
      "lag": "WITH x AS (SELECT symbol, day_no, close_price, LAG(close_price) OVER (PARTITION BY symbol ORDER BY day_no) AS prev, LAG(day_no) OVER (PARTITION BY symbol ORDER BY day_no) AS prev_day FROM prices_daily) SELECT * FROM x WHERE day_no=prev_day+1 ORDER BY close_price-prev LIMIT 10",
      "rank": "WITH x AS (SELECT symbol, day_no, avg_score, ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY avg_score DESC, day_no) AS rn FROM daily_sentiment) SELECT * FROM x WHERE rn<=2",
      "moving": "WITH x AS (SELECT symbol, day_no, AVG(avg_score) OVER (PARTITION BY symbol ORDER BY day_no RANGE BETWEEN 6 PRECEDING AND CURRENT ROW) AS ma FROM daily_sentiment) SELECT * FROM x LIMIT 20",
      "quintiles": central + """ , bins AS (SELECT pairs.*, NTILE(5) OVER (ORDER BY sent, symbol, day_no) AS q FROM pairs)
        SELECT q, COUNT(*) AS n, AVG(sent) AS mood, AVG(ret_next)*10000 AS bps,
        AVG(CASE WHEN ret_next>0 THEN 1.0 ELSE 0.0 END) AS up_share FROM bins GROUP BY q ORDER BY q""",
      "moments": central + """ SELECT COUNT(*) AS n, AVG(sent) AS x, AVG(sent*sent) AS xx,
        AVG(ret_next) AS y, AVG(ret_next*ret_next) AS yy, AVG(sent*ret_next) AS xy,
        AVG(ret) AS z, AVG(ret*ret) AS zz, AVG(sent*ret) AS xz FROM pairs""",
      "bot_impact": "SELECT symbol, is_bot, AVG(compound) AS mood FROM posts_scored GROUP BY symbol, is_bot",
      "early_late": "SELECT symbol, AVG(early_score) AS early, AVG(late_score) AS late FROM daily_sentiment GROUP BY symbol"
    }
    # Store early/late separately for the optional final query.
    queries["early_late"] = "SELECT symbol, AVG(pos_share) AS positive_share, AVG(neg_share) AS negative_share FROM daily_sentiment GROUP BY symbol"
    queries["share_all"] = "SELECT symbol, AVG(avg_score) AS human, AVG(avg_score_all) AS all_posts FROM daily_sentiment GROUP BY symbol"
    results = {}
    for name, sql in queries.items():
        results[name] = pd.read_sql_query(sql, con)
    assert not con.execute("PRAGMA foreign_key_check").fetchall()
    m = results["moments"].iloc[0]
    if m["n"] > 2:
        same = panel.dropna(subset=["sent", "ret_next", "ret"])
        assert len(same) == m["n"]
        if same.sent.nunique() > 1 and same.ret_next.nunique() > 1:
            sql_corr = (m.xy - m.x*m.y) / np.sqrt((m.xx-m.x*m.x)*(m.yy-m.y*m.y))
            assert np.isclose(sql_corr, correlation(same), atol=1e-9, equal_nan=True)
        if same.sent.nunique() > 1 and same.ret.nunique() > 1:
            sql_same = (m.xz - m.x*m.z) / np.sqrt((m.xx-m.x*m.x)*(m.zz-m.z*m.z))
            assert np.isclose(sql_same, correlation(same, "sent", "ret"), atol=1e-9, equal_nan=True)
    with (out / "queries.sql").open("w", encoding="utf-8") as f:
        for name, sql in queries.items():
            f.write(f"-- {name}\n{sql.strip()};\n\n")
    with (out / "sql_results.txt").open("w", encoding="utf-8") as f:
        for name, result in results.items():
            f.write(f"\n{name}\n{result.to_string(index=False)}\n")
    con.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    test_scorer()
    print(f"CryptoWatch | {START.date()} to {END.date()} | seed {SEED}")
    files = ["coins.csv", "sentiment_lexicon.csv", "modifiers.csv", "prices_daily.csv", "posts.csv"]
    c, l, m, rawp, rawt = [load_table(args.data, name) for name in files]
    coins = {symbol(r["symbol"]): r["name"] for r in c}
    lex = {r["word"].lower(): float(r["score"]) for r in l}
    mods = {r["word"].lower(): (r["type"].lower(), float(r["factor"]) if r["factor"] else 1.0) for r in m}
    cp, pc = clean_prices_core(rawp, coins)
    missing_days(cp, coins)
    ct, tc = clean_posts_core(rawt, coins)
    print("Price cleaning:", pc, "\nPost cleaning:", tc)
    unknown = extend_lexicon(ct, lex, mods, coins)
    pd.DataFrame(unknown.most_common(100), columns=["word", "count"]).to_csv(out / "unknown_tokens.csv", index=False)
    # Optional manually reviewed lexicon extension, CSV columns word,score.
    ext = Path(args.data) / "lexicon_extension.csv"
    if ext.exists():
        lex.update({r["word"].lower(): float(r["score"]) for r in load_table(ext.parent, ext.name)})
    posts = pd.DataFrame(ct)
    scores = posts.text.map(lambda t: score_text(t, lex, mods))
    posts["raw_score"] = scores.map(lambda x: x[0])
    posts["hits"] = scores.map(lambda x: x[1])
    posts["compound"] = posts.raw_score.map(compound)
    posts["label"] = posts.raw_score.map(label_from_total)
    print("Bot handles:", Counter(posts.loc[posts.is_bot, "author_handle"]).most_common(10))
    print("Bot texts:", Counter(posts.loc[posts.is_bot, "text"]).most_common(10))
    print("Mean compound by source and bot flag:")
    print(posts.groupby(["source", "is_bot"]).compound.mean())
    prices = clean_prices_vector(pd.DataFrame(rawp), coins)
    core_keys = {(r["symbol"], r["trade_date"]) for r in cp}
    vector_keys = set(zip(prices.symbol, prices.trade_date))
    assert core_keys == vector_keys, "Price cleaning mismatch"
    panel, daily, exploded = build_panel(prices, posts, coins)
    assert len(panel) == len(coins) * len(pd.date_range(START, END))
    for name, table in [("prices_daily", prices), ("daily_sentiment", daily),
                        ("posts_scored", exploded.drop(columns=["coins"], errors="ignore")),
                        ("panel", panel)]:
        table.to_csv(out / (name + ".csv"), index=False)
    print("Return array:", panel.ret.to_numpy().shape, panel.ret.to_numpy().dtype)
    print("Return percentiles:", np.nanpercentile(panel.ret, [1, 5, 50, 95, 99]))
    print("Trusted coverage:", panel.groupby("symbol").sent.apply(lambda x: x.notna().mean()))
    print("Lead correlation:", correlation(panel), "Same day:", correlation(panel, "sent", "ret"))
    numpy_report(panel, out)
    sensitivity_report(panel, posts, prices, coins,
                       {r["word"].lower(): float(r["score"]) for r in l}, mods, out)
    eda_report(panel, out)
    interval, pvalue = uncertainty(panel, np.random.default_rng(SEED))
    print("Date bootstrap interval:", interval, "Permutation p:", pvalue)
    charts(panel, posts, out)
    sql_analysis(coins, prices, daily, exploded, panel, out,
                 {symbol(r["symbol"]): r.get("category", "") for r in c})


if __name__ == "__main__":
    main()
