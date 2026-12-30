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
