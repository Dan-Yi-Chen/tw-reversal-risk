"""Report Table 1.2: the numbers marked "rerun" in the answers to the other teams.

The report used XGBoost 3.4.1 for these reruns. Other versions change the third decimal of some AUROC values.

Run: python -B notebooks/report_checks/table_1_2.py     (about 1 minute)
"""
from common import KEY, _prepare, auc, compare, folds, np, panel, pd, prices, published_check, refit, save, scored

COST = .00585                 # 0.1425% fee on each side and 0.3% tax on the sale, no discount
t, p, f = scored(), panel(), folds()
published_check(t, .02)
dev, test = t[t.year.between(2021, 2023)], t[t.year >= 2024]
rows = []

# Q1: how many events that fall 10% first are back at their start price within 60 days of the barrier day? (2016-2023)
d = _prepare(prices())
close, day, code = d.adj_close.to_numpy(float), d.date.to_numpy(), d.code.to_numpy()
fell = p[(p.date < "2024-01-01") & (p.outcome == "fell_first")]
row = fell[KEY].merge(d[KEY].reset_index().rename(columns={"index": "row"}), on=KEY, validate="one_to_one").row.to_numpy(int)
hit = row + fell.hit_day.to_numpy(int)
last = np.minimum(hit + 60, len(d) - 1)
ok = (hit + 60 < len(d)) & (code[last] == code[row]) & (day[last] <= np.datetime64("2023-12-31"))
back = [close[h + 1:h + 61].max() >= close[r] for h, r in zip(hit[ok], row[ok])]
rows.append(("Q1", "back at the start price within 60 days %", 47, 100 * np.mean(back), 0))

# Q2: events that reach neither barrier
neither = dev.outcome.str.startswith("neither")
flat = neither & (dev.end_return_20d.abs() < .02)
is_hit = ~p.outcome.str.startswith("neither").to_numpy()
hit_only = refit({f"hit_only_{y}": (f[y][0] & is_hit, f[y][1] & is_hit) for y in ("2021", "2022", "2023")})
diff = []
for y in ("2021", "2022", "2023"):
    g = dev[(dev.fold == y) & ~neither]
    diff.append(auc(g.assign(score=hit_only[f"hit_only_{y}"])) - auc(g))
rows += [("Q2", "neither barrier, development events %", 25.5, 100 * (~is_hit)[(p.date < "2024-01-01").to_numpy()].mean(), 1),
         ("Q2", "of the validation events, ended within 2% of the start %", 6.2, 100 * flat.mean(), 1), ("Q2", "AUROC on those events", .513, auc(dev[flat]), 3),
         ("Q2", "AUROC change when training without the neither events", -.003, np.mean(diff), 3)]

# Q3: purging
removed = {}
for y in (2021, 2022, 2023, 2024):
    b = p[p.date < f"{y}-01-01"]
    removed[y] = (b.label_end >= f"{y}-01-01")
share = {y: 100 * m.mean() for y, m in removed.items()}
rows += [("Q3", "smallest share removed %", 1.0, min(share.values()), 1), ("Q3", "largest share removed %", 2.5, max(share.values()), 1),
         ("Q3", "events before 2024", 21498, len(removed[2024]), 0), ("Q3", "removed in the final round", 239, int(removed[2024].sum()), 0),
         ("Q3", "of these from 2020-2021", 0, int(removed[2024][p.date.dt.year.isin((2020, 2021))].sum()), 0)]     # the two 2024 AUROC values of Q3 come from the published version: weaker_2024.py

# Q5-Q7: cutoff fixed at the 80th percentile of the two previous years (2022-2023 for every test year)
parts = []
for y in range(2021, 2027):
    first = min(y, 2024)
    past = t[t.year.isin((first - 2, first - 1)) & (t.label_end < f"{first}-01-01")]
    g = t[t.year == y]
    parts.append(g.assign(flag=g.score >= np.percentile(past.score, 80)))
flags = pd.concat(parts, ignore_index=True)
by_year = pd.DataFrame([{"year": y, "events": len(g), "flagged_share": g.flag.mean(), "reversal_rate": g.y.mean(), "reversal_rate_flagged": g.y[g.flag].mean(),
                         "lift_points": 100 * (g.y[g.flag].mean() - g.y.mean())} for y, g in flags.groupby("year")])
save(by_year, "table_1_2_fixed_cutoff_by_year.csv")
print(by_year.round(3).to_string(index=False))
top = lambda g, k: g[g.score.rank(pct=True) > 1 - k]
rows += [("Q5-Q7", "top 20% of the test events that rise 10% first %", 32, 100 * (top(test, .2).outcome == "rose_first").mean(), 0),
         ("Q5-Q7", "smallest yearly lift, points", 6, by_year.lift_points.min(), 0), ("Q5-Q7", "largest yearly lift, points", 11, by_year.lift_points.max(), 0),
         ("Q5-Q7", "reversal rate, all events 2021-2026 %", 54.0, 100 * flags.y.mean(), 1), ("Q5-Q7", "reversal rate, flagged events %", 63.8, 100 * flags.y[flags.flag].mean(), 1)]
compare(rows, "table_1_2_check.csv")

# Q8: the top 10%, and what selling them would have saved after costs (next open to the close of day 20)
q8 = pd.DataFrame([{"period": name, "group": f"top {k:.0%}", "events": len(top(g, k)), "reversal_rate": top(g, k).y.mean(), "mean_return": top(g, k).hold_return.mean(),
                    "saved_after_cost": -top(g, k).hold_return.mean() - COST} for name, g in (("2021-2023", dev), ("2024-2026", test)) for k in (.05, .1, .2, .3)])
save(q8, "table_1_2_top_groups.csv")
print(q8.round(4).to_string(index=False))
print("Report Q8: 64% to 69% of the top 10% reverse; no excess return is claimed")
