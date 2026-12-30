"""Data-dependent draft interpretations for the notebook."""
import numpy as np
import pandas as pd
import cryptowatch as cw

def fmt(value, digits=3):
    return f"{value:.{digits}f}" if value is not None and np.isfinite(value) else "unavailable"

def chart_notes(panel, posts):
    price = panel.pivot(index="trade_date", columns="symbol", values="close")
    price_change = (price.ffill().iloc[-1] / price.bfill().iloc[0] - 1) * 100
    best = price_change.idxmax() if price_change.notna().any() else "none"
    nbot = int(posts.is_bot.sum())
    total = len(posts)
    lead = cw.correlation(panel)
    same = cw.correlation(panel, "sent", "ret")
    lines = [
      ("01_prices", f"The largest observed rebased change is {best}, at {fmt(price_change.max(),1)}%. "
       "This compares each coin from its first available close to its last available close. "
       "A line chart makes relative movements over time easy to compare."),
      ("02_volume", f"The cleaned sample contains {total:,} posts, including {nbot:,} bot-like posts. "
       "Bot flags can change apparent activity and should be checked before interpreting volume. "
       "Lines show how daily counts change across the snapshot."),
      ("03_hour", f"Bot-like posts account for {nbot/total:.1%} of cleaned posts." if total else "There are no cleaned posts.",
       "Hourly counts help identify when activity is concentrated. A line chart compares the 24 UTC hours."),
      ("04_returns", f"Median daily log return is {fmt(panel.ret.median())}. "
       "Large moves can widen a coin's distribution and deserve review. Box plots compare spread and outliers by coin."),
      ("05_sentiment", f"Trusted daily sentiment has median {fmt(panel.sent.median())} and skew {fmt(panel.sent.skew())}. "
       "The distribution shows whether scores cluster around a narrow range. A histogram displays that concentration."),
      ("06_scatter", f"The pooled next-day correlation is {fmt(lead)}. "
       "A scatter plot shows the spread of returns at each sentiment level. The association alone cannot establish a causal effect."),
      ("07_quintiles", "Quintile means compare the next-day return across ordered sentiment groups. "
       "Ties are split by row order, so adjacent groups can have equal scores. Bars make the group averages comparable."),
      ("08_lags", f"The same-day correlation is {fmt(same)}, compared with {fmt(lead)} for the next day. "
       "Positive offsets refer to later returns. A line chart makes the timing profile visible."),
      ("09_heatmap", "Coin-level correlations may be unstable when trusted observations are sparse. "
       "Compare the pooled result with individual cells before drawing conclusions. A heatmap displays the coin and offset dimensions together.")
    ]
    return "\n\n".join(f"### {row[0]}\n" + " ".join(row[1:]) for row in lines)

def memo(panel, interval, pvalue):
    lead, same = cw.correlation(panel), cw.correlation(panel, "sent", "ret")
    n = len(panel.dropna(subset=["sent","ret_next"]))
    valid = panel.dropna(subset=["sent","ret","ret_next"])
    early = cw.correlation(valid, "early_score", "ret_next")
    late = cw.correlation(valid, "late_score", "ret_next")
    return f"""### Draft memo to the head of research

The frozen synthetic snapshot contains {n:,} trusted coin-days with a next-day return. The pooled correlation between sentiment and the next day's return is {fmt(lead)}, compared with {fmt(same)} for the same day. The date-resampled interval runs from {fmt(interval[0])} to {fmt(interval[1])}, and the within-coin permutation p-value is {fmt(pvalue)}. Early and late sentiment have next-day correlations of {fmt(early)} and {fmt(late)} on the matched modelling sample.

The desk can use these numbers to describe timing in this simulated sample. A positive offset measures an association with a later return. It does not establish that mood caused a price move or that a strategy would earn money. Coins share market shocks, and adjacent days can be dependent. The interval resamples dates independently, so it may understate uncertainty when serial dependence is strong. Testing many offsets, coins and thresholds also increases the chance of an apparently strong result.

Before considering any operational use, evaluate a fixed rule on unseen periods with realistic timing and transaction costs. Review the sensitivity and regime tables alongside the main estimate. The simulated prices and posts cannot support claims about the real crypto market."""

def diagnostics(panel, lag_table, sensitivity):
    lead = cw.correlation(panel)
    same = cw.correlation(panel, "sent", "ret")
    valid = lag_table.dropna(subset=["correlation"])
    peak = valid.loc[valid.correlation.abs().idxmax()] if len(valid) else None
    if peak is None:
        timing = "The lag profile has insufficient variation for a correlation."
    else:
        timing = (f"The largest absolute correlation occurs at k={int(peak.k):+d}, "
                  f"with r={fmt(peak.correlation)}. Positive k refers to future returns, "
                  "while negative k refers to past returns.")
    t = panel[panel.sent.notna()]
    early = [cw.correlation(t, "early_score", y) for y in ("ret", "ret_next")]
    late = [cw.correlation(t, "late_score", y) for y in ("ret", "ret_next")]
    changes = sensitivity["lead"].sub(lead).abs().dropna()
    if len(changes):
        largest = f"The largest change in lead correlation comes from {changes.idxmax()}."
    else:
        largest = "The variants do not provide enough variation to compare correlations."
    groups = []
    for name, g in panel.groupby("regime", observed=True):
        n = len(g.dropna(subset=["sent","ret_next"]))
        se = 1 / np.sqrt(n-3) if n > 3 else np.nan
        groups.append(f"{name}: n={n}, nominal Fisher-z standard error {fmt(se)}")
    return f"""### Timing and uncertainty

{timing} Same-day r={fmt(same)} and next-day r={fmt(lead)}. These are descriptive associations.

### Early and late posts

Early-day correlations are {fmt(early[0])} for today and {fmt(early[1])} for tomorrow. Late-day correlations are {fmt(late[0])} and {fmt(late[1])}. Late posts may react to price changes already observed during the day, so timing matters for any lead claim.

### Sensitivity and regimes

{largest} Thresholds change which days enter the comparison. Regime sample sizes and nominal standard errors are {", ".join(groups) or "unavailable"}. The errors assume independent observations and can be too small when coins or dates move together. Full-snapshot regime cutoffs are for description only.
"""
