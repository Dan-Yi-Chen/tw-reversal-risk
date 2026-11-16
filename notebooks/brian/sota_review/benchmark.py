"""Score project baselines and same-sample literature-method comparisons."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import (CUTOFF, EXTERNAL, FROZEN, PUBLIC, RUN, binary_metrics,
                     dump, make_tree, paired_intervals, save_csv, tree_proba)
from .prepare_comparison import DANNY_PAPER, DANNY_TECH, PAPER_XGB, load_danny_experiment_helpers

KEY = ["code", "date"]
SEEDS = (0, 1, 2)


def recommendation():
    return json.loads((PUBLIC / "recommendation.json").read_text(encoding="utf-8"))


def direction(train, name):
    return 1 if roc_auc_score(train.y.astype(int), train[name]) >= .5 else -1


def logistic():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=.1, max_iter=3000))


def baseline_scores(train, valid, columns):
    ytr = train.y.astype(int)
    scores = {"always_reversal": (np.ones(len(valid)), np.ones(len(valid), dtype=int))}
    for feature in ["rise_5d", "first_drop"]:
        scores[f"rule_{feature}"] = (direction(train, feature) * valid[feature].to_numpy(), False)
    # Project placebo: training labels shuffled within calendar years. Features and evaluation labels fixed.
    placebo = []
    for seed in SEEDS:
        rng = np.random.default_rng(161126 + seed)
        permuted = ytr.to_numpy(copy=True)
        for ix in train.groupby(train.date.dt.year).indices.values():
            permuted[ix] = rng.permutation(permuted[ix])
        model = make_tree("xgboost", seed).fit(train[columns], permuted)
        placebo.append(model.predict_proba(valid[columns])[:, 1].astype(float))
    scores["shuffle_placebo_xgb"] = (np.mean(placebo, axis=0), None)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        lr = logistic().fit(train[columns], ytr)
    scores["selected_logistic"] = (lr.predict_proba(valid[columns])[:, 1], None)
    rf = []
    for seed in SEEDS:
        estimator = RandomForestClassifier(n_estimators=500, min_samples_leaf=20, max_features="sqrt",
                                           n_jobs=4, random_state=seed).fit(train[columns], ytr)
        rf.append(estimator.predict_proba(valid[columns])[:, 1])
    scores["selected_rf"] = (np.mean(rf, axis=0), None)
    for model in ["lightgbm", "xgboost"]:
        scores[f"selected_{model}"] = (tree_proba(model, train, valid, columns)[:, 1], None)
    return scores


def select_paper_indicators(train, classes):
    """Paper-style gain ranking and Spearman > .9 pruning using training data only."""
    x = train[PAPER_XGB]
    ranker = make_tree("xgboost", 0, classes).fit(x, train.y.astype(int))
    corr = x.corr(method="spearman").abs()
    ranked = sorted(PAPER_XGB, key=lambda c: (-ranker.feature_importances_[PAPER_XGB.index(c)], c))
    kept = []
    for c in ranked:
        if all(not (corr.loc[c, other] > .9) for other in kept):
            kept.append(c)
        if len(kept) == 12:
            break
    assert len(kept) == 12
    return kept


def main_binary_common(columns):
    d = pd.read_parquet(RUN / "main_common.parquet")
    tr, va = d.loc[d.train], d.loc[~d.train]
    paper12 = select_paper_indicators(tr, 2)
    scores = baseline_scores(tr, va, columns)
    scores["kang_indicator_xgboost"] = (tree_proba("xgboost", tr, va, paper12)[:, 1], None)
    p = va[KEY + ["y"]].copy()
    for arm, (value, _) in scores.items():
        p[arm] = value
    p.to_parquet(RUN / "main_common_tabular.parquet", index=False)
    return paper12


def fit_lightgbm65(train, val, diagnostic):
    accumulators = [[], []]
    for seed in SEEDS:
        estimator = LGBMClassifier(n_estimators=800, learning_rate=.05, num_leaves=63,
                                   min_child_samples=1000, subsample=.5, subsample_freq=1,
                                   colsample_bytree=.7, reg_lambda=1.0,
                                   random_state=seed, verbose=-1, n_jobs=4)
        estimator.fit(train[DANNY_PAPER], train.y.astype(int))
        for v, bucket in zip([val, diagnostic], accumulators):
            bucket.append(estimator.predict_proba(v[DANNY_PAPER]))
    return [np.mean(a, axis=0) for a in accumulators]


def main_kang(columns):
    df = pd.read_parquet(RUN / "kang_daily.parquet")
    tr, va = df.loc[df.train], df.loc[~df.train]
    diagnostic = pd.read_parquet(RUN / "kang_acute_diagnostic.parquet")
    # Training rows and their labels must mature before the final split for every method.
    assert tr.date.lt(CUTOFF).all() and tr.label_end.lt(CUTOFF).all()
    paper12 = select_paper_indicators(tr, 3)
    combined = pd.concat([va, diagnostic], ignore_index=True)
    pa = {}
    for name, model, group in [("selected_xgboost", "xgboost", columns),
                               ("selected_lightgbm", "lightgbm", columns),
                               ("kang_indicator_xgboost", "xgboost", paper12),
                               ("danny_lightgbm_56", "lightgbm", DANNY_TECH)]:
        pa[name] = tree_proba(model, tr, combined, group, classes=3)
        print("Taiwan Kang:", name, flush=True)
    wide_val, wide_diag = fit_lightgbm65(tr, va, diagnostic)
    pa["danny_lightgbm_65"] = np.concatenate([wide_val, wide_diag])
    n = len(va)
    for name, frame, slc in [("kang_daily", va, slice(0, n)), ("kang_acute_diagnostic", diagnostic, slice(n, None))]:
        out = frame[KEY + ["y"]].copy()
        for arm, prob in pa.items():
            for cl, score in enumerate(prob[slc].T):
                out[f"{arm}__p{cl}"] = score
        out.to_parquet(RUN / f"{name}_tabular.parquet", index=False)
    return paper12


def full_main(columns):
    tr = pd.read_parquet(EXTERNAL / "development_enriched.parquet")
    fv = pd.read_parquet(EXTERNAL / "test_features_enriched.parquet")
    labels = pd.read_parquet(FROZEN / "test_labels.parquet")
    va = fv.merge(labels[KEY + ["y"]], on=KEY, validate="one_to_one").dropna(subset=["y"])
    assert len(tr) == 14801 and len(va) == 11796 and tr.label_end.lt(CUTOFF).all()
    out = va[KEY + ["y"]].copy()
    for arm, (value, _) in baseline_scores(tr, va, columns).items():
        out[arm] = value
    out.to_parquet(RUN / "main_full_tabular.parquet", index=False)


def score_main(name, include_lstm):
    frame = pd.read_parquet(RUN / f"{name}_tabular.parquet")
    if include_lstm:
        seq = pd.read_parquet(RUN / f"{name}_lstm.parquet")
        frame = frame.merge(seq[KEY + ["p1"]].rename(columns={"p1": "kang_ohlcv_lstm"}),
                            on=KEY, validate="one_to_one")
    arms = [c for c in frame if c not in KEY + ["y"]]
    rows = []
    for period, group in frame.groupby(frame.date.dt.year):
        for arm in arms:
            decision = False if arm.startswith("rule_") else None
            rows.append(dict(task=name, period=period, arm=arm, n=len(group),
                             positive_rate=group.y.mean(),
                             **binary_metrics(group.y, group[arm], group.date, decision)))
    result = pd.DataFrame(rows)
    summary = result.groupby(["task", "arm"], sort=False).mean(numeric_only=True).drop(columns="period")
    return rows, summary.reset_index()


def score_kang(name):
    _, danny_metrics = load_danny_experiment_helpers()
    d = pd.read_parquet(RUN / f"{name}_tabular.parquet")
    lstm = pd.read_parquet(RUN / f"{name}_lstm.parquet").rename(columns={f"p{i}": f"kang_ohlcv_lstm__p{i}" for i in range(3)})
    d = d.merge(lstm, on=KEY, validate="one_to_one")
    arms = [c.removesuffix("__p0") for c in d if c.endswith("__p0")]
    rows = []
    for period, group in list(d.groupby(d.date.dt.year)) + [("pooled", d)]:
        y = group.y.to_numpy(dtype=int)
        share = np.bincount(y, minlength=3) / len(y)
        for arm in arms:
            p = group[[f"{arm}__p{i}" for i in range(3)]].to_numpy()
            assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1, atol=1e-6)
            r = danny_metrics(y, p, share)
            hit = y != 2
            y_dir = (y[hit] == 1).astype(int)
            dir_score = p[hit, 1] / np.maximum(p[hit, 0] + p[hit, 1], 1e-12)
            stoploss = (y == 1).astype(int)
            rows.append(dict(task=name, period=period, arm=arm, n=len(y),
                             take_profit_rate=share[0], stop_loss_rate=share[1], timeout_rate=share[2],
                             auroc_macro=r["macro_auc"], auroc_weighted=r["weighted_auc"],
                             auroc_take_profit=r["auc_per_class"][0], auroc_stop_loss=r["auc_per_class"][1],
                             auroc_timeout=r["auc_per_class"][2], accuracy=r["acc"],
                             f1_macro=r["f1_macro"], f1_weighted=r["f1_weighted"],
                             ap_macro=np.mean([average_precision_score((y == k).astype(int), p[:, k]) for k in range(3)]),
                             direction_auroc=roc_auc_score(y_dir, dir_score),
                             stop_loss_top20=stoploss[p[:, 1] >= np.quantile(p[:, 1], .8)].mean()))
    return rows


def aggregate():
    binary = [score_main(name, paired) for name, paired in [("main_full", False), ("main_common", True)]]
    save_csv(PUBLIC / "main_yearly.csv", binary[0][0] + binary[1][0])
    summary = pd.concat([b[1] for b in binary], ignore_index=True)
    save_csv(PUBLIC / "main_averages.csv", summary)
    paired = pd.read_parquet(RUN / "main_common_tabular.parquet")
    ls = pd.read_parquet(RUN / "main_common_lstm.parquet").rename(columns={"p1": "kang_ohlcv_lstm"})
    paired = paired.merge(ls[KEY + ["kang_ohlcv_lstm"]], on=KEY, validate="one_to_one")
    ci = paired_intervals(paired, [("selected_xgboost", "kang_indicator_xgboost"),
                                    ("selected_xgboost", "kang_ohlcv_lstm")], [2024, 2025, 2026])
    save_csv(PUBLIC / "main_sota_paired.csv", ci)
    kang = score_kang("kang_daily") + score_kang("kang_acute_diagnostic")
    save_csv(PUBLIC / "kang_metrics.csv", kang)
    print(summary[["task", "arm", "auroc", "ap", "within_date_auroc"]].to_string(index=False), flush=True)
    k = pd.DataFrame(kang)
    print(k.loc[k.period.eq("pooled"), ["task", "arm", "n", "auroc_macro", "auroc_weighted",
                                         "direction_auroc", "auroc_timeout"]].to_string(index=False), flush=True)


def fit():
    columns = recommendation()["features"]
    main12 = main_binary_common(columns)
    kang12 = main_kang(columns)
    full_main(columns)
    dump(PUBLIC / "benchmark_features.json", {
        "selected": columns, "paper_xgb_candidate_indicators": PAPER_XGB,
        "paper_xgb_selected_MAIN": main12, "paper_xgb_selected_Kang": kang12,
        "danny56": DANNY_TECH, "danny65": DANNY_PAPER,
        "scope": "Taiwan task transfer, paper-style OHLCV or indicator families and baseline comparators; "
                 "original Korean published models/corpora are separate references",
    })


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregate", action="store_true")
    if parser.parse_args().aggregate:
        aggregate()
    else:
        fit()
