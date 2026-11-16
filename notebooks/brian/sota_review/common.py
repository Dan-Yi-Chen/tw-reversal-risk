"""Frozen inputs and common evaluation for the Brian project comparison."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "_archive/feature_sota_review"
FROZEN = ROOT / "_archive/workspace/artifacts/proposal_2019_2023_v1"
EXTERNAL = ROOT / "_archive/external_features_v1"
PUBLIC = ROOT / "sota_review"
CUTOFF = pd.Timestamp("2024-01-01")
DEVELOPMENT = (2020, 2021, 2022, 2023)
EVALUATION = (2024, 2025, 2026)
METRICS = ["auroc", "ap", "accuracy", "precision", "recall", "f1", "top20"]
FEATURES = json.loads((ROOT / "team/data/feature_sets.json").read_text(encoding="utf-8"))
CONFIGS = {
    "xgboost": dict(n_estimators=200, max_depth=3, learning_rate=.05,
                    min_child_weight=20, subsample=.8, colsample_bytree=1.,
                    reg_lambda=5., objective="binary:logistic", eval_metric="logloss",
                    tree_method="hist", n_jobs=4, verbosity=0),
    "lightgbm": dict(n_estimators=300, learning_rate=.03, num_leaves=15,
                     min_child_samples=200, subsample=.8, subsample_freq=1,
                     colsample_bytree=.7, reg_lambda=1., verbose=-1, n_jobs=4),
}


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
                          encoding="utf-8", newline="\n")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")


def make_tree(model, seed, classes=2):
    params = {**CONFIGS[model], "random_state": seed}
    if model == "lightgbm":
        return LGBMClassifier(**params)
    if classes == 3:
        params.update(objective="multi:softprob", eval_metric="mlogloss", num_class=3)
    return XGBClassifier(**params)


def tree_proba(model, train, valid, columns, seeds=(0, 1, 2), target="y", classes=2):
    y = train[target].astype(int)
    assert set(y.unique()) == set(range(classes))
    probabilities = []
    for seed in seeds:
        estimator = make_tree(model, seed, classes).fit(train[columns], y)
        assert list(estimator.classes_) == list(range(classes))
        probabilities.append(estimator.predict_proba(valid[columns]).astype(np.float64))
    return np.mean(probabilities, axis=0)


def within_date_auc(y, score, dates):
    """Pair-weighted AUC comparing positive/negative events ON the same date only."""
    df = pd.DataFrame({"date": np.asarray(dates), "y": y, "p": score})
    rank = df.groupby("date")["p"].rank()
    agg = df.assign(positive_rank=rank * df.y).groupby("date").agg(
        n=("y", "size"), positives=("y", "sum"), ranks=("positive_rank", "sum"))
    pairs = agg.positives * (agg.n - agg.positives)
    return float((agg.ranks - agg.positives * (agg.positives + 1) / 2).sum() / pairs.sum())


def binary_metrics(y, p, dates, decision=None, use_within=True):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    assert np.isfinite(p).all()
    pred = p >= .5 if decision is None else decision
    result = dict(auroc=roc_auc_score(y, p), ap=average_precision_score(y, p))
    if pred is not False:
        result.update(accuracy=accuracy_score(y, pred),
                      precision=precision_score(y, pred, zero_division=0),
                      recall=recall_score(y, pred, zero_division=0),
                      f1=f1_score(y, pred, zero_division=0))
    result["top20"] = y[p >= np.quantile(p, .8)].mean() if np.ptp(p) > 0 else np.nan
    if use_within:
        result["within_date_auroc"] = within_date_auc(y, p, dates)
    return result


def weighted_auc_layout(y, p):
    order = np.argsort(p, kind="stable")
    y = np.asarray(y, dtype=float)[order]
    starts = np.r_[0, np.flatnonzero(np.diff(np.asarray(p)[order])) + 1]
    return order, y, starts


def weighted_auc(layout, weights):
    order, y, starts = layout
    w = weights[order]
    positive = np.add.reduceat(w * y, starts)
    negative = np.add.reduceat(w * (1 - y), starts)
    den = positive.sum() * negative.sum()
    return np.dot(positive, np.cumsum(negative) - .5 * negative) / den if den else np.nan


def paired_intervals(frame, arms, years):
    calendar = pd.read_csv(FROZEN / "market_sessions.csv", parse_dates=["date"])
    samples = {arm: [] for arm in arms}
    points = {arm: [] for arm in arms}
    rows = []
    for year in years:
        d = frame.loc[frame.date.dt.year.eq(year)]
        date_index = pd.DatetimeIndex(calendar.loc[calendar.date.dt.year.eq(year), "date"])
        index = date_index.get_indexer(d.date)
        assert (index >= 0).all()
        rng = np.random.default_rng(130108 + year)
        y = d.y.to_numpy(dtype=int)
        models = {n: weighted_auc_layout(y, d[n]) for n in {v for pair in arms for v in pair}}
        sampled = {arm: np.empty(1000) for arm in arms}
        for _ in range(1000):
            starts = rng.integers(0, len(date_index), math.ceil(len(date_index) / 20))
            selected = ((starts[:, None] + np.arange(20)) % len(date_index)).ravel()[:len(date_index)]
            w = np.bincount(selected, minlength=len(date_index))[index]
            values = {n: weighted_auc(layout, w) for n, layout in models.items()}
            for arm in arms:
                sampled[arm][_] = values[arm[0]] - values[arm[1]]
        for a, b in arms:
            arm = (a, b)
            estimate = roc_auc_score(y, d[a]) - roc_auc_score(y, d[b])
            lo, hi = np.nanquantile(sampled[arm], [.025, .975])
            rows.append(dict(period=str(year), candidate=a, reference=b, delta=estimate, lo=lo, hi=hi))
            samples[arm].append(sampled[arm])
            points[arm].append(estimate)
    for a, b in arms:
        arm = (a, b)
        for name, n in [("all_years", len(years)), ("first_two", 2)]:
            lo, hi = np.nanquantile(np.mean(samples[arm][:n], axis=0), [.025, .975])
            rows.append(dict(period=name, candidate=a, reference=b,
                             delta=np.mean(points[arm][:n]), lo=lo, hi=hi))
    return rows
