"""Report 6.1.1: why the test AUROC of 2024 is lower. Every analysis here was made after the test results were known.

It explains the published model and changes nothing in it.

Run: python -B notebooks/report_checks/weaker_2024.py     (about 1 minute; use XGBoost 3.1.1 or 3.2.0)
"""
from common import auc, compare, draws, folds, np, panel, pd, published_check, refit, save, scored, taiex
from scipy.stats import rankdata

YEARS, OTHERS = (2021, 2022, 2023, 2024, 2025, 2026), (2021, 2022, 2023, 2025, 2026)
CRASH = {2020: ("2020-03-19", "2020-04-21"), 2024: ("2024-08-05", "2024-08-30"), 2025: ("2025-04-07", "2025-05-08")}
t, p = scored(), panel()
published_check(t, 1e-9)
t = t[t.year >= 2021].reset_index(drop=True)
t["month"] = t.date.dt.month
t["within_month"] = t.score - t.groupby(["year", "month"]).score.transform("mean")
ix = taiex()
volatile_days = ix.index[ix.pct_change().rolling(20).std() * 252 ** .5 >= .30]
t["volatile"] = t.date.isin(volatile_days)
of = {y: t[t.year == y] for y in YEARS}
mean_others = lambda fn: np.mean([fn(of[y]) for y in OTHERS])


def quick_auc(y, s):
    n1 = y.sum()
    return (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def cross_month_share(g):
    n = g.groupby("month").y.agg(["sum", "size"])
    return 1 - (n["sum"] * (n["size"] - n["sum"])).sum() / (g.y.sum() * (1 - g.y).sum())


def episode(frame, y):
    return frame[frame.date.between(*CRASH[y])]


rows = [("6.1.1", "2024 AUROC", .544, auc(of[2024]), 3), ("6.1.1", "other five years, mean AUROC", .584, mean_others(auc), 3),
        ("6.1.1", "2024 within-month AUROC", .556, auc(of[2024], "within_month"), 3),
        ("6.1.1", "other five years, mean within-month AUROC", .551, mean_others(lambda g: auc(g, "within_month")), 3)]
print("share of reversal/continuation pairs from different months, 2024:", round(cross_month_share(of[2024]), 3), "(report: more than 90%)")

# --- the three crashes ---
low = {y: ix[a:b].idxmin() for y, (a, b) in CRASH.items()}
after = lambda y, k: 100 * (ix.iloc[ix.index.get_loc(low[y]) + k] / ix[low[y]] - 1)
fell = lambda y, k: 100 * (ix[low[y]] / ix.iloc[ix.index.get_loc(low[y]) - k] - 1)
before = ix[:low[2020]].iloc[-60:]
rows += [("6.1.1", "TAIEX over 2 and 5 August 2024 %", -12, fell(2024, 2), 0), ("6.1.1", "TAIEX 7-9 April 2025 %", -18, fell(2025, 3), 0),
         ("6.1.1", "TAIEX to the low of 19 March 2020 %", -29, 100 * (before.iloc[-1] / before.max() - 1), 0),
         ("6.1.1", "trading days of that fall", 39, len(before) - 1 - int(before.argmax()), 0)]
for y, d10, d40 in ((2020, 13, 25), (2024, 13, 13), (2025, 13, 25)):
    rows += [("Figure 6.2", f"TAIEX 10 days after the {y} low %", d10, after(y, 10), 0), ("Figure 6.2", f"TAIEX 40 days after the {y} low %", d40, after(y, 40), 0)]
calm = p[(p.date < "2024-01-01") & ~p.date.isin(volatile_days)]
e20 = episode(p, 2020)
rows += [("6.1.1", "events 19 March to 21 April 2020", 884, len(e20), 0), ("6.1.1", "their reversal rate %", 13, 100 * e20.y.mean(), 0),
         ("6.1.1", "reversal rate on calmer days of 2016-2023 %", 56, 100 * calm.y.mean(), 0)]
for y, n, s, rest, rev in ((2024, 374, .43, .55, 56), (2025, 599, .32, .56, 33)):
    e, o = episode(of[y], y), of[y].drop(episode(of[y], y).index)
    rows += [("6.1.1", f"events of the {y} episode", n, len(e), 0), ("6.1.1", f"mean score, {y} episode", s, e.score.mean(), 2),
             ("6.1.1", f"mean score, other days of {y}", rest, o.score.mean(), 2), ("6.1.1", f"reversal rate, {y} episode %", rev, 100 * e.y.mean(), 0)]
    if y == 2024:
        rows.append(("6.1.1", "reversal rate, other days of 2024 %", 56, 100 * o.y.mean(), 0))
for m, s, rev in ((1, .58, 36), (7, .56, 70)):
    g = of[2024][of[2024].month == m]
    rows += [("6.1.1", f"2024 month {m}: mean score", s, g.score.mean(), 2), ("6.1.1", f"2024 month {m}: reversal rate %", rev, 100 * g.y.mean(), 0)]
g = of[2024]
aug = g.month == 8
rows.append(("6.1.1", "2024 AUROC with August shifted to the yearly mean", .552, auc(g.assign(score=g.score.where(~aug, g.score - g.score[aug].mean() + g.score.mean()))), 3))

# --- retraining: does the model carry over what followed the 2020 crash? ---
train, test = folds()["test"]
crash20 = p.date.between(*CRASH[2020]).to_numpy()
volatile = p.date.isin(volatile_days).to_numpy()
jobs = {"no_crash2020_test": (train & ~crash20, test), "no_volatile_test": (train & ~volatile, test),
        "no_purge_test": ((p.date < "2024-01-01").to_numpy(), test)}
rng, calm_days = np.random.default_rng(0), p.date[train & ~volatile].unique()
size = p[train].groupby("date").size()
for k in range(3):
    order = rng.permutation(calm_days)
    n = size.reindex(order).cumsum()
    jobs[f"random_{k}_test"] = (train & ~p.date.isin(n[n <= crash20.sum()].index).to_numpy(), test)
new = {k: p.loc[test, ["date", "y"]].assign(score=v) for k, v in refit(jobs).items()}
new["main"] = p.loc[test, ["date", "y"]].assign(score=t.loc[t.fold == "test", "score"].to_numpy())


def lowered(s):
    """How far the mean score of the volatile days of 2024 lies below that of the other days of 2024."""
    s = s[s.date.dt.year == 2024]
    v = s.date.isin(volatile_days)
    return s.score[~v].mean() - s.score[v].mean()


less = {k: 100 * (1 - lowered(v) / lowered(new["main"])) for k, v in new.items()}
rows += [("6.1.1", "August 2024 scores lowered less without the 884 events %", 26, less["no_crash2020_test"], 0),
         ("6.1.1", "same, without all highly volatile days %", 52, less["no_volatile_test"], 0),
         ("6.1.1", "2024 AUROC without purging", .543, auc(new["no_purge_test"][lambda s: s.date.dt.year == 2024]), 3)]
print("lowered by", {k: round(float(lowered(new[k])), 4) for k in ("main", "no_crash2020_test", "no_volatile_test")})
print("same, after removing about as many random events:", [round(float(less[f"random_{k}_test"]), 1) for k in range(3)], "%")

# --- how sure is the gap? ---
boot = {}
for y in YEARS:
    f = of[y].reset_index(drop=True)
    yy, ss = f.y.to_numpy(), f.score.to_numpy()
    boot[y] = np.array([quick_auc(yy[i], ss[i]) for i in draws(f, 20261216 + y)])
gap = boot[2024] - np.mean([boot[y] for y in OTHERS], axis=0)
point = np.array([auc(of[y]) for y in YEARS])
sim = np.random.default_rng(1).normal(0, [boot[y].std() for y in YEARS], (200000, 6))
lo, hi = np.quantile(gap, [.025, .975])
rows += [("6.1.1", "2024 minus the other five years", -.040, auc(of[2024]) - mean_others(auc), 3), ("6.1.1", "95% interval, low", -.067, lo, 3),
         ("6.1.1", "95% interval, high", -.002, hi, 3),
         ("6.1.1", "chance of such a gap with equally good years %", 21, 100 * (sim.mean(1) - sim.min(1) >= point.mean() - point.min()).mean(), 0)]
compare(rows, "weaker_2024_check.csv")
save(pd.DataFrame([{"year": y, "events": len(of[y]), "reversal_rate": of[y].y.mean(), "auroc": auc(of[y]), "within_month_auroc": auc(of[y], "within_month"),
                    "cross_month_pairs": cross_month_share(of[y])} for y in YEARS]), "weaker_2024_by_year.csv")
save(t.groupby(["year", "month"]).agg(events=("y", "size"), mean_score=("score", "mean"), reversal_rate=("y", "mean")).reset_index(), "weaker_2024_by_month.csv")
