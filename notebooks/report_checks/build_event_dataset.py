"""Build the event dataset: one row per labelled event with its 225 inputs, its label and the main-model score.

The files hold derived values only (ratios, indicators, returns), no daily prices, volumes or margin balances.
docs/DATASET.md describes them. Output: data/event_dataset/ (ignored by git; attached to a GitHub release).

Run: python -B notebooks/report_checks/build_event_dataset.py     (about 1 minute; XGBoost 3.1.1 or 3.2.0)
"""
import hashlib

from common import BRIAN, COLS, HERE, KEY, REPO, folds, np, panel, pd, published_check, scored

OUT = REPO / "data/event_dataset"
OUT.mkdir(parents=True, exist_ok=True)
INFO = {
    "code": ("id", "Stock code (string)"),
    "date": ("id", "Prediction day t+1: the first lower close after the rally. Inputs use data up to this day"),
    "peak_date": ("id", "Day t: the five-day closing high"),
    "split": ("id", "train (2016-2023), purged (2016-2023, label window reaches 2024, not used for the final model) or test (2024-2026)"),
    "y": ("label", "1 = reversal, 0 = continuation"),
    "outcome": ("label", "fell_first, rose_first, neither_lower or neither_higher"),
    "hit_day": ("label", "Trading day (1-20) on which the first barrier was reached; empty if neither"),
    "label_end": ("label", "Last day the label depends on (day 20)"),
    "end_return_20d": ("label", "Close of day 20 / close of the prediction day - 1"),
    "rise_5d": ("event", "Gain over the five days up to t"),
    "first_drop": ("event", "Close of t+1 / close of t - 1; the one-feature baseline"),
    "known_data_error": ("event", "Empty, or the data error of report section 7.3 that affects the event"),
    "score_xgb225": ("score", "Main-model score. 2019-2023: model trained on earlier years only; 2024-2026: final model; empty before 2019"),
}

p, t = panel(), scored()
published_check(t, 1e-9)
train, test = folds()["test"]
bad = pd.read_csv(HERE / "known_data_errors.csv", dtype={"code": str}, parse_dates=["date"]).rename(columns={"error": "known_data_error"})
data = (p.assign(split=np.select([train, test], ["train", "test"], "purged"))
        .merge(bad, on=KEY, how="left", validate="one_to_one")
        .merge(t[KEY + ["score"]].rename(columns={"score": "score_xgb225"}), on=KEY, how="left", validate="one_to_one"))
data["score_xgb225"] = data.score_xgb225.astype(float)          # so that the CSV and the Parquet file hold the same numbers
data = data[list(INFO) + COLS].sort_values(["date", "code"], ignore_index=True)
assert data.split.value_counts().to_dict() == {"train": 21259, "test": 12501, "purged": 239}
assert data.known_data_error.notna().sum() == 130 and not data.duplicated(KEY).any()
data.to_parquet(OUT / "events_225.parquet", index=False, compression="zstd")
data.to_csv(OUT / "events_225.csv.gz", index=False, encoding="utf-8", date_format="%Y-%m-%d", compression={"method": "gzip", "mtime": 0})


TEXT = pd.read_csv(HERE / "input_definitions.csv").set_index("input").definition


def describe(name):
    base, suffix = (name[:-3], name[-2:]) if name.endswith(("_d5", "_a5")) else (name, "")
    return {"": TEXT[base], "d5": f"{base} - {base} 5 days earlier", "a5": f"{base}_d5 - {base}_d5 5 days earlier"}[suffix]


group = pd.read_csv(BRIAN / "feature_manifest.csv").set_index("feature").group
columns = pd.DataFrame([{"column": k, "role": r, "group": "", "description": s} for k, (r, s) in INFO.items()]
                       + [{"column": k, "role": "input", "group": group[k], "description": describe(k)} for k in COLS])
columns["missing_share"] = data[columns.column].isna().mean().round(4).to_numpy()
columns.to_csv(OUT / "columns.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
names = ("events_225.parquet", "events_225.csv.gz", "columns.csv")
(OUT / "SHA256SUMS.txt").write_text("".join(f"{hashlib.sha256((OUT / n).read_bytes()).hexdigest()}  {n}\n" for n in names), encoding="utf-8", newline="\n")
print(data.shape, {n: f"{(OUT / n).stat().st_size / 1e6:.1f} MB" for n in names})
