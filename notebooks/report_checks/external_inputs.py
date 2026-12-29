"""Report 5.1.1, Table 5.3 and Figure 5.2: how each of the nine external market inputs relates to the label.

Development events only (2016-2023); the test period is not read. For each input the events are sorted into thirds
by its value. The table gives the reversal rate of each third, the difference between the highest and the lowest
third with a 95% interval (20-trading-day blocks, 1,000 draws, seed 0, as in notebooks/danny/market_check.py), the
share of events with a value, and the largest absolute rank correlation across prediction days with any of the 27
market inputs of the main model.

Run: python -B notebooks/report_checks/external_inputs.py     (under 1 minute; no model is trained)
"""
from common import COLS, compare, market, np, panel, pd, save, taiex
from twrisk.features.market import MARKET_FEATURES, market_by_date

NAMES = {"ext_vix": "VIX level", "ext_taiex_vol20": "TAIEX 20-session volatility", "ext_sp500_ret20": "S&P 500, 20-session return",
         "ext_sox_ret20": "Philadelphia Semiconductor, 20-session return", "ext_kospi_ret20": "KOSPI, 20-session return",
         "ext_gold_ret20": "Gold, 20-session return", "ext_wti_ret20": "WTI crude oil, 20-session return",
         "ext_usdtwd_chg20": "USD/TWD, 20-session change", "ext_ust10y_chg20": "U.S. 10-year yield, 20-session change"}
# Table 5.3 of the report: coverage %, lowest, middle and highest third %, high minus low (pp), interval (pp), max |rho|
REPORT = {"ext_vix": (100.0, 58.6, 53.5, 48.5, -10.1, -19.1, -2.0, .17), "ext_taiex_vol20": (99.7, 58.6, 57.1, 45.1, -13.6, -21.1, -5.7, .15),
          "ext_sp500_ret20": (99.5, 51.1, 55.1, 54.7, 3.6, -4.6, 12.3, .59), "ext_sox_ret20": (99.5, 51.0, 56.1, 53.7, 2.7, -4.9, 11.2, .69),
          "ext_kospi_ret20": (99.7, 50.1, 56.7, 54.0, 4.0, -4.0, 12.2, .62), "ext_gold_ret20": (99.5, 53.0, 55.4, 52.5, -0.5, -6.7, 5.4, .20),
          "ext_wti_ret20": (99.5, 52.1, 53.2, 55.5, 3.3, -5.0, 12.4, .11), "ext_usdtwd_chg20": (99.5, 56.9, 52.0, 51.9, -5.0, -11.1, 0.7, .42),
          "ext_ust10y_chg20": (99.5, 52.7, 53.3, 54.8, 2.2, -5.7, 10.8, .16)}

p = panel()
dev = p[p.date.dt.year <= 2023].copy()
assert len(dev) == 21498 and list(NAMES) == MARKET_FEATURES
ext = market_by_date(dev.date, market())
ext["date"] = ext.date.astype(dev.date.dtype)
dev = dev.merge(ext, on="date", how="left", validate="many_to_one")
# All events of a day share a value, so the cut between two thirds can fall inside a day. Such ties are split in the
# order (date, code), and the bootstrap numbers its blocks in the same order; another order moves a rate or a bound slightly.
dev = dev.sort_values(["date", "code"]).reset_index(drop=True)
cal = pd.DatetimeIndex(taiex().index)
dev["block"] = cal.get_indexer(dev.date) // 20
assert (dev.block >= 0).all()
mkt = [c for c in COLS if c.startswith("mkt_")]
assert len(mkt) == 27
day = dev.drop_duplicates("date").set_index("date")

rows, checks = [], []
for col, name in NAMES.items():
    d = dev[dev[col].notna()]
    third = pd.qcut(d[col].rank(method="first"), 3, labels=False).to_numpy()
    blk = pd.factorize(d.block)[0]
    nb, y, lo, hi = blk.max() + 1, d.y.to_numpy(float), third == 0, third == 2
    w = np.random.default_rng(0).multinomial(nb, np.full(nb, 1 / nb), size=1000)
    boot = ((w @ np.bincount(blk, y * hi, nb)) / (w @ np.bincount(blk, hi.astype(float), nb))
            - (w @ np.bincount(blk, y * lo, nb)) / (w @ np.bincount(blk, lo.astype(float), nb)))
    assert not np.isnan(boot).any()
    ci = np.percentile(boot, [2.5, 97.5])
    rho = day[mkt].corrwith(day[col], method="spearman").abs()
    r = dict(input=col, name=name, events=len(d), coverage_pct=100 * len(d) / len(dev), lowest_third_pct=100 * y[lo].mean(),
             middle_third_pct=100 * y[third == 1].mean(), highest_third_pct=100 * y[hi].mean(),
             high_minus_low_pp=100 * (y[hi].mean() - y[lo].mean()), ci_low_pp=100 * ci[0], ci_high_pp=100 * ci[1],
             max_abs_rank_corr=rho.max(), with_market_input=rho.idxmax())
    rows.append(r)
    got = (r["coverage_pct"], r["lowest_third_pct"], r["middle_third_pct"], r["highest_third_pct"], r["high_minus_low_pp"],
           r["ci_low_pp"], r["ci_high_pp"], r["max_abs_rank_corr"])
    for label, rep, val, dec in zip(("coverage %", "lowest third %", "middle third %", "highest third %", "high minus low (pp)",
                                     "interval low (pp)", "interval high (pp)", "max |rho|"), REPORT[col], got, (1, 1, 1, 1, 1, 1, 1, 2)):
        checks.append(("Table 5.3", f"{name}: {label}", rep, val, dec))
table = pd.DataFrame(rows)
print(table.drop(columns="name").round(2).to_string(index=False))
print("development events", len(dev), "on", len(day), "prediction days")
save(table, "external_inputs_thirds.csv")
compare(checks, "external_inputs_check.csv")
