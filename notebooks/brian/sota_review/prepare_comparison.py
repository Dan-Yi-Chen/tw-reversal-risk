"""Freeze comparable Taiwanese samples for MAIN and Kang's daily three-class task."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (CUTOFF, EXTERNAL, FEATURES, FROZEN, PUBLIC, ROOT, RUN,
                     dump, sha)

REPO = ROOT.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO / "src"))
from twrisk.features import technical_features, margin_features, paper_features, PAPER_FEATURES
from twrisk.features.technical import _ewm
from twrisk.labels import KANG_KIM, make_labels

WINDOW = 100
MONTH_CAP = 1400
SAMPLE_SEED = 161126
KEY = ["code", "date"]
RAW_COLUMNS = ["adj_open", "adj_high", "adj_low", "adj_close", "volume_shares"]
OHLC_INDICATORS = ["rsi_14", "cci_20", "mfi_14", "macd", "macd_signal", "macd_hist",
                   "adx_14", "atr_14", "bb_pct_b", "bb_width", "flow_ratio_20"]
EMA_ADDITIONS = ["kang_ema_gap5", "kang_ema_gap20", "kang_ema_gap60"]
PAPER_XGB = OHLC_INDICATORS + list(PAPER_FEATURES) + EMA_ADDITIONS
DANNY_TECH = FEATURES["original66"]["features"][:56]
DANNY_PAPER = DANNY_TECH + list(PAPER_FEATURES)


def load_danny_experiment_helpers():
    """Load the pure functions from Danny's script without executing the Korean runner."""
    source = REPO / "notebooks/danny/kr_vs_sota.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    from twrisk.evaluate import auroc
    from sklearn.metrics import accuracy_score, f1_score
    namespace = {"pd": pd, "np": np, "WINDOW": WINDOW, "make_labels": make_labels,
                 "START": pd.Timestamp("2019-01-01"), "TEST_END": pd.Timestamp("2026-09-22"),
                 "auroc": auroc, "accuracy_score": accuracy_score, "f1_score": f1_score}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ["sample", "metrics"]]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    return namespace["sample"], namespace["metrics"]


def historical_feature_helpers():
    archive = RUN.parent / "workspace"
    path_source = archive / "event_specific_features.py"
    source = archive / "danny_features.py"
    namespace = {"np": np, "pd": pd}
    for file, names in [
        (path_source, {"PATH_SPEC", "PATH_FEATURES", "rally_path_features"}),
        (source, {"ALLOC_SPEC", "CONTEXT_SPEC", "HISTORY_SPEC", "ALLOCATION", "CONTEXT", "HISTORY",
                  "stock_features", "context_features"}),
    ]:
        tree = ast.parse(file.read_text(encoding="utf-8-sig"))
        nodes = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in names)
                 or (isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id in names for t in n.targets))]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(file), "exec"), namespace)
    return namespace["stock_features"], namespace["context_features"]


def choose_daily_samples(labels, complete):
    labels = labels.merge(complete, on=KEY, how="inner", validate="one_to_one")
    labels.loc[:, "train"] = labels.date.lt(CUTOFF) & labels.label_end.lt(CUTOFF)
    labels = labels.loc[labels.train | labels.date.ge(CUTOFF)].copy()
    pieces = []
    pool = []
    rng = np.random.default_rng(SAMPLE_SEED)
    for (train, month), group in labels.groupby(["train", labels.date.dt.to_period("M")], sort=True):
        count = min(len(group), MONTH_CAP)
        selected = np.sort(rng.choice(len(group), size=count, replace=False))
        pieces.append(group.iloc[selected])
        pool.append({"month": str(month), "train": bool(train), "eligible": len(group), "sampled": count})
    return pd.concat(pieces, ignore_index=True), pool


def normalize_sequences(values, positions, target):
    wanted = values[positions[:, None] - np.arange(WINDOW - 1, -1, -1)[None, :]]
    # Match the paper's 100 OHLCV inputs with scale-free input transformations.
    price = wanted[..., :4] / wanted[:, -1:, 3:4] - 1.
    volume = np.log1p(wanted[..., 4:5])
    volume -= volume.mean(axis=1, keepdims=True)
    target[..., :4] = price
    target[..., 4:5] = volume


def prepare():
    px = pd.read_parquet(FROZEN / "prices_through2026.parquet")
    px = px.loc[px.adj_close.notna()].sort_values(KEY).reset_index(drop=True)
    assert not px.duplicated(KEY).any()
    complete_rows = []
    by_code = px.groupby("code", sort=False)
    for code, g in by_code:
        raw = g[RAW_COLUMNS].to_numpy(dtype=float)
        valid = np.isfinite(raw).all(axis=1) & (raw[:, :4] > 0).all(axis=1) & (raw[:, 4] >= 0)
        warm = pd.Series(valid, dtype=int).rolling(WINDOW, min_periods=WINDOW).sum().eq(WINDOW)
        complete_rows.append(g.loc[warm.to_numpy(), KEY].assign(stock_pos=np.flatnonzero(warm)))
    complete = pd.concat(complete_rows, ignore_index=True)
    main_train = pd.read_parquet(EXTERNAL / "development_enriched.parquet")
    eval_feats = pd.read_parquet(EXTERNAL / "test_features_enriched.parquet")
    main_test = eval_feats.merge(pd.read_parquet(FROZEN / "test_labels.parquet")[KEY + ["y", "label_end"]],
                                 on=KEY, how="left", validate="one_to_one").dropna(subset=["y"])
    main = pd.concat([main_train, main_test], ignore_index=True).merge(complete, on=KEY, validate="one_to_one")
    main["train"] = main.date.lt(CUTOFF)
    main = main.sort_values(KEY).reset_index(drop=True)
    print("MAIN all/eligible:", len(main_train) + len(main_test), len(main), flush=True)

    danny_sample, _ = load_danny_experiment_helpers()
    kang_all = danny_sample(px, KANG_KIM)
    daily, pool = choose_daily_samples(kang_all, complete)
    # Optional diagnostic: a model trained on Kang's daily population scored on acute events.
    acute = pd.read_parquet(FROZEN / "all_events.parquet")[KEY]
    bridge = kang_all.merge(acute, on=KEY, validate="one_to_one").loc[lambda d:d.date.ge(CUTOFF)]
    bridge = bridge.merge(complete, on=KEY, validate="one_to_one").assign(train=False)
    kang_keys = pd.concat([daily[KEY], bridge[KEY]], ignore_index=True).drop_duplicates()
    union = pd.concat([main[KEY], kang_keys], ignore_index=True).drop_duplicates().sort_values(KEY)
    union = union.merge(complete, on=KEY, validate="one_to_one").reset_index(drop=True)
    assert union.stock_pos.ge(WINDOW - 1).all()
    union["sequence_row"] = np.arange(len(union))
    wanted = set(union.code)
    quoted_groups = {code: rows for code, rows in union.groupby("code", sort=False)}
    event_dates = {code: g.date for code, g in acute.groupby("code", sort=False)}
    stock_features, context_features = historical_feature_helpers()
    stock_parts = []
    sequences = np.lib.format.open_memmap(RUN / "sequences.npy", mode="w+", dtype="float32",
                                          shape=(len(union), WINDOW, 5))
    features = []
    contexts = []
    codes = list(by_code.groups)
    for start in range(0, len(codes), 128):
        subset = px.loc[px.code.isin(codes[start:start+128])]
        tech = technical_features(subset)
        contexts.append(tech[KEY + ["ret_1", "ret_5", "turnover_ratio_20"]])
        paper = paper_features(subset)
        for n, name in zip([5, 20, 60], EMA_ADDITIONS):
            paper[name] = subset.adj_close.reset_index(drop=True) / _ewm(
                subset.code.reset_index(drop=True), subset.adj_close.reset_index(drop=True), 2/(n+1), n) - 1
        keys = union.loc[union.code.isin(codes[start:start+128]), KEY]
        values = (keys.merge(tech, on=KEY, validate="one_to_one")
                  .merge(margin_features(subset), on=KEY, validate="one_to_one")
                  .merge(paper, on=KEY, validate="one_to_one"))
        features.append(values)
        for code, g in subset.groupby("code", sort=False):
            if code not in wanted:
                continue
            rows = quoted_groups[code]
            positions = rows.stock_pos.to_numpy(dtype=int)
            assert np.array_equal(g.date.to_numpy()[positions], rows.date.to_numpy())
            arr = np.empty((len(rows), WINDOW, 5), dtype=np.float32)
            raw = g[RAW_COLUMNS].to_numpy(dtype=np.float64)
            for j in range(0, len(rows), 512):
                normalize_sequences(raw, positions[j:j+512], arr[j:j+512])
            sequences[rows.sequence_row.to_numpy()] = arr
            extra = stock_features(g, event_dates.get(code, pd.DatetimeIndex([])))
            extra = extra.reindex(pd.DatetimeIndex(rows.date))
            extra["code"] = code
            stock_parts.append(extra.rename_axis("date").reset_index())
        print("Kang/MAIN observations built, stocks", min(start+128, len(codes)), "/", len(codes), flush=True)
    sequences.flush()
    full = (union.merge(pd.concat(features, ignore_index=True), on=KEY, validate="one_to_one")
            .merge(pd.concat(stock_parts, ignore_index=True), on=KEY, validate="one_to_one")
            .merge(context_features(pd.concat(contexts, ignore_index=True)), on=KEY, validate="one_to_one"))
    # MAIN values from the existing experiment stay authoritative, including known MFI behavior.
    check = main.merge(full[KEY + FEATURES["legacy32"]["features"]], on=KEY, suffixes=("", "_check"))
    numeric_errors = {}
    for name in FEATURES["legacy32"]["features"]:
        x, z = check[name].to_numpy(dtype=float), check[name+"_check"].to_numpy(dtype=float)
        comparable = np.isfinite(x) & np.isfinite(z)
        numeric_errors[name] = {"max_abs_error": np.max(np.abs(x[comparable] - z[comparable]), initial=0),
                                "nan_mask_differences": int(np.count_nonzero(np.isnan(x) != np.isnan(z)))}
    main = main.merge(full[KEY + ["sequence_row"] + [n for n in PAPER_XGB if n not in main]],
                      on=KEY, validate="one_to_one")
    for name, dataset in [("kang_daily", daily), ("kang_acute_diagnostic", bridge)]:
        joined = dataset.drop(columns=["stock_pos"]).merge(full, on=KEY, validate="one_to_one").sort_values(KEY)
        joined.to_parquet(RUN / f"{name}.parquet", index=False)
        print(name, len(joined), joined.groupby(["train", joined.date.dt.year]).size().to_dict(), flush=True)
    main.to_parquet(RUN / "main_common.parquet", index=False)
    dump(PUBLIC / "comparison_cohorts.json", {
        "source_commit": "3c187fd",
        "danny_source_sha256": sha(REPO / "notebooks/danny/kr_vs_sota.py"),
        "danny_reused": ["sample", "metrics"], "label_source_sha256": sha(REPO / "src/twrisk/labels.py"),
        "market": "Taiwan", "daily_sampling_seed": SAMPLE_SEED, "daily_cap_per_calendar_month": MONTH_CAP,
        "window": WINDOW, "warmup": "Full 100 valid daily OHLCV quotes, including prediction day.",
        "label_maturity": "MAIN and Kang training require label_end before 2024-01-01.",
        "main_full_mature_train": len(main_train), "main_full_mature_later": len(main_test),
        "main_common_train": int(main.train.sum()), "main_common_later": int((~main.train).sum()),
        "full_daily_with_mature_kang_labels_and_warmup_before_ohlcv_filter": len(kang_all),
        "daily_sample_months": pool, "daily_sample_rows": len(daily), "acute_diag_rows": len(bridge),
        "main_rebuilt32_diagnostics": numeric_errors, "paper_feature_columns": PAPER_XGB,
    })
    print("Prepared all head-to-head matrices.", flush=True)


if __name__ == "__main__":
    prepare()
