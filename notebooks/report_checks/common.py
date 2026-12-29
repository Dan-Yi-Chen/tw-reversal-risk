"""Shared loading for the final-report checks: events, 225 inputs, price paths, main-model scores, intervals.

Everything follows the published pipeline in notebooks/brian/sota_review/presentation_xgb225 (read only):
  data      data package e0d7b104ee98, prices up to 2026-11-16
  features  the frozen copy of commit 7ccd418 kept in that folder
  model     experiment_core.fit_model: XGBoost, 225 inputs, fixed settings, seeds 0/1/2 averaged, n_jobs=2

Set TWDATA_HOME to the data folder (the one with tidy/ inside) before running a check.
Caches go to data/report_checks/ (ignored by git). Scores are cached per XGBoost version, because versions
do not give bit-identical trees: 3.1.1 and 3.2.0 give the published scores, 3.4.1 differs slightly.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BRIAN = REPO / "notebooks/brian/sota_review/presentation_xgb225"
CACHE = REPO / "data/report_checks"
os.environ.setdefault("TWR_SOURCE", str(BRIAN / "sources/feature_source_7ccd418"))
os.environ.setdefault("XGB225_RUN_DIR", str(CACHE / "xgb225_run"))
Path(os.environ["XGB225_RUN_DIR"]).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BRIAN))

import experiment_core as c     # noqa: E402  (read only)
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402
import xgboost                   # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from twrisk.labels import MAIN, _prepare, find_events, make_labels  # noqa: E402
from twrisk.splits import final_split, walk_forward  # noqa: E402

KEY, COLS = c.KEY, list(c.COLS225)
VALID_YEARS = (2019, 2020, 2021, 2022, 2023)
SCORES = CACHE / f"scores_xgb{xgboost.__version__}"


@lru_cache(1)
def prices():
    assert c.fingerprint() == c.FP, "the data in TWDATA_HOME is not data package e0d7b104ee98"
    return c.load_prices(end=c.END, adjust=True, with_margin=True)


@lru_cache(1)
def market():
    return c.load_market(end=c.END)


@lru_cache(1)
def taiex():
    """TAIEX close, indexed by date (also the trading calendar of the block bootstrap)."""
    m = market()
    return m[m.series == "TAIEX"].set_index("date").close.sort_index()


@lru_cache(1)
def panel():
    """The 33,999 labelled events: label, 225 inputs and the 20-day path of closing prices after the prediction day."""
    path = CACHE / "panel.parquet"
    if path.exists():
        return pd.read_parquet(path)
    px = prices()
    ev = find_events(px)
    lab = make_labels(px, MAIN, at=ev, include_holdout=True).dropna(subset=["y"])
    feats = c.RUN / "features.parquet"
    if not feats.exists():
        c.build_features(px, market(), ev[KEY]).to_parquet(feats, index=False)
    out = (lab.merge(pd.read_parquet(feats), on=KEY, validate="one_to_one")
           .merge(ev[KEY + ["peak_date", "rise_5d", "first_drop"]], on=KEY, validate="one_to_one"))
    d = _prepare(px).merge(px[KEY + ["adj_open"]], on=KEY, how="left", validate="one_to_one")
    rows = out[KEY].merge(d[KEY].reset_index().rename(columns={"index": "row"}), on=KEY, validate="one_to_one").row
    row, close, start = rows.to_numpy(int), d.adj_close.to_numpy(float), d.adj_open.to_numpy(float)
    ret = np.stack([close[row + k] for k in range(1, 21)], axis=1) / close[row][:, None] - 1
    out = out.assign(y=out.y.astype(int), history_days=d["_pos"].to_numpy()[row] + 1, max_return_20d=ret.max(1),
                     min_return_20d=ret.min(1), end_return_20d=ret[:, -1],
                     hold_return=close[row + 20] / start[row + 1] - 1)     # next open to the close of day 20
    tr, te = final_split(out)
    assert len(out) == 33999 and tr.sum() == 21259 and te.sum() == 12501
    out.to_parquet(path, index=False)
    return out


def folds():
    """{'2019': (train mask, validation mask), ..., '2023': ..., 'test': ...}, purged."""
    p = panel()
    out = {name[-4:]: (np.asarray(a), np.asarray(b)) for name, a, b in walk_forward(p, valid_years=VALID_YEARS)}
    a, b = final_split(p)
    return {**out, "test": (np.asarray(a), np.asarray(b))}


def refit(jobs, cols=COLS, workers=4):
    """jobs: {name: (train mask, score mask)}. Returns {name: scores in panel order}; cached per XGBoost version."""
    p = panel()
    SCORES.mkdir(parents=True, exist_ok=True)

    def one(item):
        name, (train, score) = item
        path = SCORES / f"{name}.parquet"
        rows = p.loc[score, KEY].reset_index(drop=True)
        if path.exists():
            q = pd.read_parquet(path)
            assert q[KEY].equals(rows) and int(q.train_events.iloc[0]) == int(train.sum()), f"stale cache: {path}"
            return name, q.score.to_numpy()
        s = c.fit_model(p.loc[train], p.loc[score], list(cols))
        rows.assign(score=s, train_events=int(train.sum())).to_parquet(path, index=False)
        print("  trained", name, int(train.sum()), "events", flush=True)
        return name, s

    with ThreadPoolExecutor(workers) as pool:
        return dict(pool.map(one, jobs.items()))


def scored():
    """Validation years 2019-2023 (each scored by a model trained on earlier years) and the test period, with scores."""
    p, f = panel(), folds()
    s = refit({f"main_{k}": v for k, v in f.items()})
    out = pd.concat([p.loc[f[k][1]].assign(fold=k, score=s[f"main_{k}"]) for k in f], ignore_index=True)
    return out.assign(year=out.date.dt.year)


def auc(frame, col="score"):
    return roc_auc_score(frame.y, frame[col])


def published_check(frame, tol):
    """Largest difference from the published yearly AUROC values; stops when it exceeds tol."""
    a = pd.read_csv(BRIAN / "annual_metrics.csv", dtype={"period": str}).set_index("period").auroc
    mine = {str(y): auc(g) for y, g in frame.groupby("year")} | {"test": auc(frame[frame.fold == "test"])}
    worst = max(abs(mine[k] - a[k]) for k in mine)
    print(f"XGBoost {xgboost.__version__}: largest AUROC difference from the published tables {worst:.6f}")
    assert worst <= tol, "scores do not reproduce the published ones; see README.md for the package versions"
    return worst


def draws(frame, seed, n=1000, block=20):
    """Row numbers of n resamples in 20-trading-day blocks, drawn within each year (all events of a day stay together)."""
    rng, cal, strata = np.random.default_rng(seed), pd.DatetimeIndex(taiex().index), []
    for yr in sorted(frame.date.dt.year.unique()):
        days = cal[(cal.year == yr) & (cal >= frame.date.min()) & (cal <= frame.date.max())]
        pos = np.where(frame.date.dt.year == yr, days.get_indexer(frame.date), -1)
        strata.append([np.flatnonzero(pos == i) for i in range(len(days))])
    for _ in range(n):
        parts = []
        for days in strata:
            first = rng.integers(0, len(days), int(np.ceil(len(days) / block)))
            parts += [days[i] for i in ((first[:, None] + np.arange(block)) % len(days)).ravel()[:len(days)]]
        yield np.concatenate(parts)


def save(frame, name):
    frame.to_csv(HERE / name, index=False, float_format="%.6f", lineterminator="\n")
    print("saved", name, frame.shape)


def compare(rows, name):
    """rows: (section, statement, report value as printed, computed value, decimals). Prints, saves and checks them."""
    t = pd.DataFrame(rows, columns=["section", "item", "report", "computed", "decimals"])
    t["match"] = [round(float(a), d) == round(float(b), d) or abs(a - b) <= 0.5000001 * 10 ** -d
                  for a, b, d in zip(t.report, t.computed, t.decimals)]
    print(t.drop(columns="decimals").to_string(index=False))
    save(t.drop(columns="decimals"), name)
    print(f"{int(t.match.sum())} of {len(t)} numbers match the report")
    return t
