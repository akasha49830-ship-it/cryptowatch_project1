"""Load the four tidy CSVs and run portable analytical SQL in SQLite."""
from pathlib import Path
import sqlite3
import pandas as pd
import numpy as np

SCHEMA = """
DROP TABLE IF EXISTS posts_scored;
DROP TABLE IF EXISTS daily_sentiment;
DROP TABLE IF EXISTS prices_daily;
DROP TABLE IF EXISTS coins;
CREATE TABLE coins (
 symbol VARCHAR(32) PRIMARY KEY, name VARCHAR(100) NOT NULL, category VARCHAR(100)
);
CREATE TABLE prices_daily (
 symbol VARCHAR(32) NOT NULL REFERENCES coins(symbol),
 trade_date VARCHAR(10) NOT NULL, day_no INTEGER NOT NULL,
 open_price DOUBLE PRECISION, high_price DOUBLE PRECISION,
 low_price DOUBLE PRECISION, close_price DOUBLE PRECISION, volume_usd DOUBLE PRECISION,
 PRIMARY KEY(symbol, day_no)
);
CREATE TABLE daily_sentiment (
 symbol VARCHAR(32) NOT NULL REFERENCES coins(symbol),
 trade_date VARCHAR(10) NOT NULL, day_no INTEGER NOT NULL,
 n_posts INTEGER NOT NULL, avg_score DOUBLE PRECISION,
 pos_share DOUBLE PRECISION, neg_share DOUBLE PRECISION,
 n_posts_all INTEGER, avg_score_all DOUBLE PRECISION,
 PRIMARY KEY(symbol, day_no)
);
CREATE TABLE posts_scored (
 post_id VARCHAR(100) NOT NULL, symbol VARCHAR(32) NOT NULL REFERENCES coins(symbol),
 post_date VARCHAR(10), post_hour INTEGER, source VARCHAR(100),
 is_bot INTEGER, raw_score DOUBLE PRECISION, compound DOUBLE PRECISION, label VARCHAR(20),
 PRIMARY KEY(post_id, symbol)
);
"""

PAIRS = """
WITH pairs AS (
 SELECT s.symbol, s.day_no, s.avg_score AS sent,
 LN(p1.close_price / p0.close_price) AS ret_next,
 LN(p0.close_price / pm.close_price) AS ret
 FROM daily_sentiment s
 INNER JOIN prices_daily p0 ON p0.symbol=s.symbol AND p0.day_no=s.day_no
 INNER JOIN prices_daily p1 ON p1.symbol=s.symbol AND p1.day_no=s.day_no+1
 LEFT JOIN prices_daily pm ON pm.symbol=s.symbol AND pm.day_no=s.day_no-1 AND pm.close_price>0
 WHERE s.n_posts>=3 AND p0.close_price>0 AND p1.close_price>0
)
"""
QUERIES = {
 "counts": """SELECT 'coins' AS table_name, COUNT(*) AS n FROM coins
 UNION ALL SELECT 'prices_daily', COUNT(*) FROM prices_daily
 UNION ALL SELECT 'daily_sentiment', COUNT(*) FROM daily_sentiment
 UNION ALL SELECT 'posts_scored', COUNT(*) FROM posts_scored""",
 "coins": "SELECT DISTINCT category AS coin_category FROM coins WHERE category IS NOT NULL ORDER BY category LIMIT 20",
 "sources": """SELECT source, COUNT(*) AS n, AVG(compound) AS mood
 FROM posts_scored GROUP BY source HAVING COUNT(*)>=3 ORDER BY n DESC""",
 "trusted": """SELECT symbol, COUNT(*) AS trusted_days FROM daily_sentiment
 WHERE n_posts>=3 GROUP BY symbol HAVING COUNT(*)>=3""",
 "inner_join": """SELECT p.symbol, p.trade_date, s.avg_score FROM prices_daily p
 INNER JOIN daily_sentiment s ON p.symbol=s.symbol AND p.day_no=s.day_no
 ORDER BY p.day_no, p.symbol LIMIT 20""",
 "left_join": """SELECT p.symbol, p.trade_date, s.avg_score FROM prices_daily p
 LEFT JOIN daily_sentiment s ON p.symbol=s.symbol AND p.day_no=s.day_no
 ORDER BY p.day_no, p.symbol LIMIT 20""",
 "worst_returns": """WITH x AS (
 SELECT symbol, day_no, close_price,
 LAG(close_price) OVER (PARTITION BY symbol ORDER BY day_no) AS prev,
 LAG(day_no) OVER (PARTITION BY symbol ORDER BY day_no) AS prev_day
 FROM prices_daily)
 SELECT symbol, day_no, LN(close_price / prev) AS log_return FROM x
 WHERE day_no=prev_day+1 AND prev>0 AND close_price>0
 ORDER BY log_return LIMIT 10""",
 "top_days": """WITH x AS (
 SELECT symbol, day_no, avg_score,
 ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY avg_score DESC, day_no) AS rn
 FROM daily_sentiment WHERE n_posts>=3)
 SELECT * FROM x WHERE rn<=2 ORDER BY symbol, rn""",
 "moving_mean": """WITH x AS (
 SELECT symbol, day_no, AVG(avg_score) OVER
 (PARTITION BY symbol ORDER BY day_no ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS ma7
 FROM daily_sentiment)
 SELECT * FROM x ORDER BY day_no, symbol LIMIT 20""",
 "quintiles": PAIRS + """, bins AS (
 SELECT pairs.*, NTILE(5) OVER (ORDER BY sent, symbol, day_no) AS q FROM pairs)
 SELECT q, COUNT(*) AS n, AVG(sent) AS mean_sent,
 AVG(ret_next)*10000 AS next_bps,
 AVG(CASE WHEN ret_next>0 THEN 1.0 ELSE 0.0 END) AS up_share
 FROM bins GROUP BY q ORDER BY q""",
 "moments": PAIRS + """SELECT COUNT(*) AS n, AVG(sent) AS x, AVG(sent*sent) AS xx,
 AVG(ret_next) AS y, AVG(ret_next*ret_next) AS yy, AVG(sent*ret_next) AS xy,
 COUNT(ret) AS n_today, AVG(CASE WHEN ret IS NOT NULL THEN sent END) AS x_today,
 AVG(CASE WHEN ret IS NOT NULL THEN sent*sent END) AS xx_today,
 AVG(ret) AS z, AVG(ret*ret) AS zz, AVG(sent*ret) AS xz FROM pairs""",
 "bot_impact": """SELECT symbol, is_bot, COUNT(*) AS n, AVG(compound) AS mood
 FROM posts_scored GROUP BY symbol, is_bot""",
 "human_vs_all": """SELECT symbol, AVG(avg_score) AS human_mood,
 AVG(avg_score_all) AS all_mood FROM daily_sentiment GROUP BY symbol"""
}

def load_database(data, database):
    data = Path(data)
    con = sqlite3.connect(database)
    con.execute("PRAGMA foreign_keys=ON")
    con.create_function("LN", 1, lambda x: float(np.log(x)) if x and x > 0 else None)
    con.executescript(SCHEMA)
    files = ["coins", "prices_daily", "daily_sentiment", "posts_scored"]
    for name in files:
        df = pd.read_csv(data / (name + ".csv"), keep_default_na=False,
                         dtype={"symbol":str, "post_id":str, "name":str, "category":str})
        if name == "prices_daily":
            df = df.rename(columns={"open":"open_price", "high":"high_price",
                                    "low":"low_price", "close":"close_price"})
        if name == "posts_scored":
            df["is_bot"] = df.is_bot.astype(str).str.lower().map(
                {"true":1, "false":0, "1":1, "0":0})
            assert df.is_bot.notna().all()
        numeric = {"day_no","open_price","high_price","low_price","close_price","volume_usd",
                   "n_posts","avg_score","pos_share","neg_share","n_posts_all",
                   "avg_score_all","post_hour","raw_score","compound"}
        for col in numeric.intersection(df.columns):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df.to_sql(name, con, if_exists="append", index=False)
    assert not con.execute("PRAGMA foreign_key_check").fetchall()
    return con

def run_queries(con, out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    results = {name:pd.read_sql_query(sql, con) for name, sql in QUERIES.items()}
    with (out / "sql_results.txt").open("w", encoding="utf-8") as f:
        for name, result in results.items():
            f.write(f"\n{name}\n{result.to_string(index=False)}\n")
    return results

def cross_check(con, moments):
    s = pd.read_sql_query("SELECT * FROM daily_sentiment WHERE n_posts>=3", con)
    p = pd.read_sql_query("SELECT symbol, day_no, close_price FROM prices_daily", con)
    a = s[["symbol","day_no","avg_score"]].merge(p, on=["symbol","day_no"])
    prev = p.rename(columns={"close_price":"prev"}).copy()
    prev["day_no"] += 1
    nxt = p.rename(columns={"close_price":"next"}).copy()
    nxt["day_no"] -= 1
    a = a.merge(prev, on=["symbol","day_no"], how="left").merge(nxt, on=["symbol","day_no"])
    a = a[(a[["close_price","next"]] > 0).all(axis=1)].copy()
    a["ret"] = np.log(a.close_price / a.prev.where(a.prev>0))
    a["ret_next"] = np.log(a["next"] / a.close_price)
    m = moments.iloc[0]
    assert len(a) == m.n
    assert a.ret.notna().sum() == m.n_today
    def corr(xy, x, xx, y, yy):
        if any(v is None for v in (xy, x, xx, y, yy)):
            return np.nan
        den = (xx-x*x)*(yy-y*y)
        return (xy-x*y)/np.sqrt(den) if den > 1e-25 else np.nan
    checks = {}
    for col, sql_r in [("ret_next", corr(m.xy,m.x,m.xx,m.y,m.yy)),
                       ("ret", corr(m.xz,m.x_today,m.xx_today,m.z,m.zz))]:
        pair = a[["avg_score",col]].dropna()
        pd_r = pair.avg_score.corr(pair[col]) if pair.avg_score.nunique()>1 and pair[col].nunique()>1 else np.nan
        if pair.avg_score.nunique() <= 1 or pair[col].nunique() <= 1:
            sql_r = np.nan
        assert np.isclose(sql_r, pd_r, atol=1e-8, equal_nan=True)
        checks[col] = pd_r
    return {"rows":len(a), **checks}

def write_readme_results(results, checks, readme="README.md"):
    path = Path(readme)
    marker = "<!-- EXECUTED SQL RESULTS -->"
    original = path.read_text(encoding="utf-8").split(marker)[0].rstrip()
    lead, same = checks["ret_next"], checks["ret"]
    def fmt(x):
        return f"{x:.3f}" if np.isfinite(x) else "unavailable"
    memo = f"""The frozen synthetic snapshot provides {checks['rows']:,} trusted coin-days with prices on the following day. The correlation between sentiment and the next day's return is {fmt(lead)}. The same-day correlation on the matched sample is {fmt(same)}. These values describe the direction and strength of the observed linear relationships. They do not show that sentiment causes price changes or that a trading strategy would be profitable.

The comparison uses at least three human English posts per coin-day. Bot detection relies on account age and follower counts, so genuine new accounts can be flagged and automated accounts can be missed. Sparse days and missing prices reduce coverage. Coins can move together, and the results depend on the selected threshold and lexicon. Examining many offsets and groups also increases the chance of finding an apparently strong link.

I recommend testing a fixed rule on later, unseen data before considering operational use. Check whether the result persists across periods and coins, and account for the timing of posts and transaction costs."""
    sections = [marker, "## Management summary draft", "", memo, "",
                "## Executed SQL results", "", f"Cross-check: {checks}", ""]
    for name, result in results.items():
        sections += [f"### {name}", "", "```sql", QUERIES[name].strip()+";", "```",
                     "", "```text", result.to_string(index=False), "```", ""]
    path.write_text(original+"\n\n"+"\n".join(sections), encoding="utf-8")
