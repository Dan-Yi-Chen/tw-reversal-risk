"""Report 7.3: retrain the main model without the 32 events of the first two data errors (settings unchanged).

known_data_errors.csv lists all 130 events touched by the four errors in the report. They were found after the
models had been trained; the published results still contain them, and so does data package e0d7b104ee98.

Run: python -B notebooks/report_checks/data_errors.py     (under 1 minute)
"""
from common import HERE, KEY, auc, compare, final_split, folds, np, panel, pd, refit, scored

p = panel()
bad = pd.read_csv(HERE / "known_data_errors.csv", dtype={"code": str}, parse_dates=["date"])
q = p[KEY].merge(bad, on=KEY, how="left", validate="one_to_one")
assert q.error.notna().sum() == len(bad) == 130
drop = q.error.isin(["depositary_receipt", "capital_reduction_4415"]).to_numpy()
assert drop.sum() == 32

f = {k: v for k, v in folds().items() if k in ("2021", "2022", "2023", "test")}
fixed = refit({f"no_error_events_{k}": (a & ~drop, b) for k, (a, b) in f.items()})
main = scored()


def top20(g):
    return 100 * g.y.to_numpy()[np.argsort(-g.score.to_numpy(), kind="stable")[:int(np.ceil(.2 * len(g)))]].mean()


frames = {k: main[main.fold == k] for k in f}
clean = {k: p.loc[b].assign(score=fixed[f"no_error_events_{k}"])[~drop[b]] for k, (a, b) in f.items()}
years = ("2021", "2022", "2023")
train, test = final_split(p)
compare([
    ("7.3", "events with a known error", 130, len(bad), 0),
    ("7.3", "of these in the final training data %", .6, 100 * q.error.notna()[train].sum() / train.sum(), 1),
    ("7.3", "of these in the validation years", 3, int(q.error.notna()[p.date.dt.year.isin((2021, 2022, 2023)).to_numpy()].sum()), 0),
    ("7.3", "of these in the test period", 0, int(q.error.notna()[np.asarray(test)].sum()), 0),
    ("7.3", "test AUROC, published data", .5782, auc(frames["test"]), 4),
    ("7.3", "test AUROC, without the 32 events", .5770, auc(clean["test"]), 4),
    ("7.3", "test top 20% reversal rate, published data %", 62.9, top20(frames["test"]), 1),
    ("7.3", "test top 20% reversal rate, without the 32 events %", 62.3, top20(clean["test"]), 1),
    ("7.3", "mean validation AUROC, published data", .5788, np.mean([auc(frames[y]) for y in years]), 4),
    ("7.3", "mean validation AUROC, without the 32 events", .5780, np.mean([auc(clean[y]) for y in years]), 4),
], "data_errors_check.csv")
