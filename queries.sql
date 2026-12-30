-- counts
SELECT 'coins' AS table_name, COUNT(*) AS n FROM coins
 UNION ALL SELECT 'prices_daily', COUNT(*) FROM prices_daily
 UNION ALL SELECT 'daily_sentiment', COUNT(*) FROM daily_sentiment
 UNION ALL SELECT 'posts_scored', COUNT(*) FROM posts_scored;

-- coins
SELECT DISTINCT category AS coin_category FROM coins WHERE category IS NOT NULL ORDER BY category LIMIT 20;

-- sources
SELECT source, COUNT(*) AS n, AVG(compound) AS mood
 FROM posts_scored GROUP BY source HAVING COUNT(*)>=3 ORDER BY n DESC;

-- trusted
SELECT symbol, COUNT(*) AS trusted_days FROM daily_sentiment
 WHERE n_posts>=3 GROUP BY symbol HAVING COUNT(*)>=3;

-- inner_join
SELECT p.symbol, p.trade_date, s.avg_score FROM prices_daily p
 INNER JOIN daily_sentiment s ON p.symbol=s.symbol AND p.day_no=s.day_no
 ORDER BY p.day_no, p.symbol LIMIT 20;

-- left_join
SELECT p.symbol, p.trade_date, s.avg_score FROM prices_daily p
 LEFT JOIN daily_sentiment s ON p.symbol=s.symbol AND p.day_no=s.day_no
 ORDER BY p.day_no, p.symbol LIMIT 20;

-- worst_returns
WITH x AS (
 SELECT symbol, day_no, close_price,
 LAG(close_price) OVER (PARTITION BY symbol ORDER BY day_no) AS prev,
 LAG(day_no) OVER (PARTITION BY symbol ORDER BY day_no) AS prev_day
 FROM prices_daily)
 SELECT symbol, day_no, LN(close_price / prev) AS log_return FROM x
 WHERE day_no=prev_day+1 AND prev>0 AND close_price>0
 ORDER BY log_return LIMIT 10;

-- top_days
WITH x AS (
 SELECT symbol, day_no, avg_score,
 ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY avg_score DESC, day_no) AS rn
 FROM daily_sentiment WHERE n_posts>=3)
 SELECT * FROM x WHERE rn<=2 ORDER BY symbol, rn;

-- moving_mean
WITH x AS (
 SELECT symbol, day_no, AVG(avg_score) OVER
 (PARTITION BY symbol ORDER BY day_no ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS ma7
 FROM daily_sentiment)
 SELECT * FROM x ORDER BY day_no, symbol LIMIT 20;

-- quintiles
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
, bins AS (
 SELECT pairs.*, NTILE(5) OVER (ORDER BY sent, symbol, day_no) AS q FROM pairs)
 SELECT q, COUNT(*) AS n, AVG(sent) AS mean_sent,
 AVG(ret_next)*10000 AS next_bps,
 AVG(CASE WHEN ret_next>0 THEN 1.0 ELSE 0.0 END) AS up_share
 FROM bins GROUP BY q ORDER BY q;

-- moments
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
SELECT COUNT(*) AS n, AVG(sent) AS x, AVG(sent*sent) AS xx,
 AVG(ret_next) AS y, AVG(ret_next*ret_next) AS yy, AVG(sent*ret_next) AS xy,
 COUNT(ret) AS n_today, AVG(CASE WHEN ret IS NOT NULL THEN sent END) AS x_today,
 AVG(CASE WHEN ret IS NOT NULL THEN sent*sent END) AS xx_today,
 AVG(ret) AS z, AVG(ret*ret) AS zz, AVG(sent*ret) AS xz FROM pairs;

-- bot_impact
SELECT symbol, is_bot, COUNT(*) AS n, AVG(compound) AS mood
 FROM posts_scored GROUP BY symbol, is_bot;

-- human_vs_all
SELECT symbol, AVG(avg_score) AS human_mood,
 AVG(avg_score_all) AS all_mood FROM daily_sentiment GROUP BY symbol;
