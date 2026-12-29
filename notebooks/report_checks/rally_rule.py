"""Report 3.1.4 and Table 3.2: why the event is "up 15% in five days", recomputed with the final labels.

Excess = reversal rate of the first declines after a rally of at least x% to an n-day high,
minus the reversal rate of all first declines after an n-day high (no minimum gain).
The parameters were chosen on 2019-2023; 2016-2018 and 2024-2026 are shown as later checks only.

Run: python -B notebooks/report_checks/rally_rule.py     (about 30 seconds)
"""
from common import KEY, MAIN, _prepare, compare, make_labels, np, pd, prices, save
from twrisk.labels import TIE_TOL, LabelRule

GAINS = (.05, .10, .15, .20, .30)
px = prices()
d = _prepare(px)
close, pos, left = d.adj_close.to_numpy(float), d["_pos"].to_numpy(), d["_left"].to_numpy()


def declines(n):
    """First declines after an n-day closing high with their labels; `rise` is the gain over the n days."""
    high = pd.Series(close).rolling(n + 1, min_periods=n + 1).max().to_numpy(copy=True)
    before, after = np.roll(close, n), np.roll(close, -1)
    ok = (pos >= n) & (left >= 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.flatnonzero(ok & np.isclose(close, high) & (close / before - 1 >= -TIE_TOL) & (after / close - 1 < -TIE_TOL))      # rounding ties are not declines
    e = pd.DataFrame({"code": d.code.to_numpy()[t + 1], "date": d.date.to_numpy()[t + 1], "rise": close[t] / before[t] - 1,
                      "drop": close[t + 1] / close[t] - 1})
    e = e.merge(make_labels(px, MAIN, at=e[KEY], include_holdout=True)[KEY + ["y"]], on=KEY).dropna(subset=["y"])
    return e.assign(y=e.y.astype(float), year=e.date.dt.year).reset_index(drop=True)


def excess(e, years, gain):
    s = e[e.year.between(*years)]
    k = s[s.rise >= gain - TIE_TOL]
    return 100 * (k.y.mean() - s.y.mean()), k, s


def interval(e, years, n=1000):
    """95% intervals from resampling whole blocks of 20 trading days, both groups together."""
    s = e[e.year.between(*years)].reset_index(drop=True)
    days = np.sort(px.loc[px.adj_close.notna(), "date"].unique())
    block = np.searchsorted(days, s.date.to_numpy()) // 20
    groups = [np.flatnonzero(block == k) for k in np.unique(block)]
    y, a, b = s.y.to_numpy(), (s.rise >= .15 - TIE_TOL).to_numpy(), (s.rise >= .20 - TIE_TOL).to_numpy()
    # sums per block, so that one resample is a sum over the drawn blocks
    tot = np.array([[y[i].sum(), len(i), y[i][a[i]].sum(), a[i].sum(), y[i][b[i]].sum(), b[i].sum()] for i in groups], float)
    rng, out = np.random.default_rng(0), []
    for _ in range(n):
        v = tot[rng.integers(0, len(groups), len(groups))].sum(0)
        out.append([100 * (v[2] / v[3] - v[0] / v[1]), 100 * (v[4] / v[5] - v[2] / v[3])])
    return np.quantile(out, [.025, .975], axis=0).T          # (excess at 15%, 20% minus 15%)


base = {n: declines(n) for n in (3, 5, 10, 20, 40, 60)}
grid = []
for n in (5, 10, 20, 40, 60):
    for g in GAINS:
        value, k, s = excess(base[n], (2019, 2023), g)
        yearly = k.groupby("year").y.mean() - s.groupby("year").y.mean()
        grid.append({"window_days": n, "minimum_gain": g, "events": len(k), "fewest_in_one_year": int(k.groupby("year").size().min()),
                     "reversal_rate": k.y.mean(), "all_declines": len(s), "all_declines_reversal_rate": s.y.mean(), "excess_points": value,
                     "years_with_positive_excess": int((yearly > 0).sum())})
grid = pd.DataFrame(grid)
save(grid, "rally_rule_grid.csv")

rows, five = [], grid[grid.window_days == 5].set_index("minimum_gain")
for g, n, least, rate, ex, years in ((.05, 78561, 11450, 49.0, 1.7, 4), (.10, 31823, 4026, 50.9, 3.7, 4), (.15, 15096, 1698, 51.9, 4.7, 5),
                                     (.20, 8153, 841, 52.5, 5.2, 5), (.30, 2585, 210, 53.2, 6.0, 5)):
    r = five.loc[g]
    for item, rep, val, dec in (("events", n, r.events, 0), ("fewest in one year", least, r.fewest_in_one_year, 0), ("reversal rate %", rate, 100 * r.reversal_rate, 1),
                                ("excess, points", ex, r.excess_points, 1), ("years with positive excess", years, r.years_with_positive_excess, 0)):
        rows.append(("Table 3.2", f"{g:.0%}: {item}", rep, val, dec))
rows += [("Table 3.2", "all declines", 253352, five.all_declines.iloc[0], 0), ("Table 3.2", "all declines, reversal rate %", 47.3, 100 * five.all_declines_reversal_rate.iloc[0], 1),
         ("3.1.4", "excess at 15%, 60-day window", 2.0, grid.query("window_days == 60 and minimum_gain == .15").excess_points.iloc[0], 1)]
for n, rep, count in ((3, 6.9, 13380), (5, 5.2, 21498)):
    value, k, _ = excess(base[n], (2016, 2023), .15)
    rows += [("3.1.4", f"excess at 15%, {n}-day window, 2016-2023", rep, value, 1), ("3.1.4", f"events, {n}-day window, 2016-2023", count, len(k), 0)]
for years, rep in (((2016, 2018), 6.9), ((2024, 2026), .4)):
    rows.append(("3.1.4", f"excess at 15%, {years[0]}-{years[1]}", rep, excess(base[5], years, .15)[0], 1))
for y, rep in ((2024, 2.4), (2025, -1.9), (2026, -.2)):
    rows.append(("3.1.4", f"excess at 15%, {y}", rep, excess(base[5], (y, y), .15)[0], 1))

ev = base[5][base[5].rise >= .15 - TIE_TOL]
dev = ev[ev.year <= 2023]
for h, rep in ((10, 49), (20, 26), (30, 15)):
    lab = make_labels(px, LabelRule(f"h{h}", h, .10, .10, "close", "sign", ("continuation", "reversal"), ""), at=dev[KEY], include_holdout=True).dropna(subset=["y"])
    rows.append(("3.1.4", f"neither barrier within {h} days, 2016-2023 %", rep, 100 * lab.outcome.str.startswith("neither").mean(), 0))
print("share of events with a first decline under 3%:", round((dev["drop"] > -.03).mean(), 3))
print("20% instead of 15% removes", round(1 - five.events[.20] / five.events[.15], 3), "of the events")

REPORT = {2019: (.9, 8.2), 2016: (4.3, 9.7), 2024: (-2.7, 3.5)}
ci = []
for years in ((2019, 2023), (2016, 2018), (2024, 2026)):
    (lo, hi), (lo2, hi2) = interval(base[5], years)
    rows += [("3.1.4", f"excess at 15%, {years[0]}-{years[1]}, 95% interval {side}", rep, val, 1) for side, rep, val in zip(("low", "high"), REPORT[years[0]], (lo, hi))]
    if years[0] == 2019:
        rows += [("3.1.4", "20% minus 15%, 95% interval low", -.5, lo2, 1), ("3.1.4", "20% minus 15%, 95% interval high", 1.6, hi2, 1)]
    ci.append({"years": f"{years[0]}-{years[1]}", "excess_15": excess(base[5], years, .15)[0], "lo": lo, "hi": hi, "gain_20_minus_15_lo": lo2, "gain_20_minus_15_hi": hi2})
save(pd.DataFrame(ci), "rally_rule_intervals.csv")
print(pd.DataFrame(ci).round(1).to_string(index=False))
compare(rows, "rally_rule_check.csv")
