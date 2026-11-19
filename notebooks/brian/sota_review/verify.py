"""Audit shared sample membership, frozen inputs, and key metrics from probabilities."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import CUTOFF, FROZEN, PUBLIC, RUN, dump, sha
from .prepare_comparison import KANG_KIM, KEY, MONTH_CAP, WINDOW


def audit():
    pool = pd.read_parquet(RUN / "kang_daily.parquet")
    main = pd.read_parquet(RUN / "main_common.parquet")
    prices = pd.read_parquet(FROZEN / "prices_through2026.parquet", columns=KEY + ["adj_close", "adj_high", "adj_low"])
    prices = prices.loc[prices.adj_close.notna()].sort_values(KEY)
    by_stock = prices.groupby("code", sort=False)
    assert int(main.train.sum()) == 13810 and int((~main.train).sum()) == 11556
    assert int(pool.train.sum()) == 75600 and int((~pool.train).sum()) == 44800
    assert pool.groupby(pool.date.dt.to_period("M")).size().max() == MONTH_CAP
    verified_paths = 0
    for dataset, horizon in [(main, 20), (pool, 29)]:
        tr = dataset.loc[dataset.train]
        assert tr.date.lt(CUTOFF).all() and tr.label_end.lt(CUTOFF).all()
        assert dataset.loc[~dataset.train, "date"].ge(CUTOFF).all()
        sample = dataset.sample(n=200, random_state=113119)
        for code, part in sample.groupby("code"):
            path = by_stock.get_group(code).set_index("date")
            for row in part.itertuples():
                i = path.index.get_loc(row.date)
                assert i >= WINDOW - 1
                c = path.adj_close.iloc[i]
                future = path.iloc[i+1:i+1+horizon]
                assert len(future) == horizon and row.label_end == future.index[-1]
                high = future.adj_close if horizon == 20 else future.adj_high
                low = future.adj_close if horizon == 20 else future.adj_low
                band = .10 if horizon == 20 else KANG_KIM.up
                up = np.flatnonzero(high.to_numpy() / c >= 1 + band)
                down = np.flatnonzero(low.to_numpy() / c <= 1 - band)
                first_up, first_down = up[0] if len(up) else np.inf, down[0] if len(down) else np.inf
                if first_up < first_down:
                    expected = 0
                elif first_down < first_up:
                    expected = 1
                else:
                    expected = int(future.adj_close.iloc[-1] <= c) if horizon == 20 else 2
                assert int(row.y) == expected
                verified_paths += 1
    for task in ["main_common", "kang_daily", "kang_acute_diagnostic"]:
        lstm = pd.read_parquet(RUN / f"{task}_lstm.parquet")
        tabular = pd.read_parquet(RUN / f"{task}_tabular.parquet")
        pd.testing.assert_frame_equal(lstm[KEY].reset_index(drop=True),
                                      tabular[KEY].reset_index(drop=True), check_exact=True)
        assert not lstm.duplicated(KEY).any()
        assert np.isfinite(lstm.filter(regex="^p[0-2]$")).all().all()
    verification = json.loads((PUBLIC / "selected_feature_verification.json").read_text(encoding="utf-8"))
    old32 = json.loads((PUBLIC.parent / "feature32/spec.json").read_text(encoding="utf-8"))["features"]
    rec = json.loads((PUBLIC / "recommendation.json").read_text(encoding="utf-8"))
    assert len(rec["features"]) == 34 and rec["features"][:32] == old32
    state = json.loads((RUN / "initial_state.json").read_text(encoding="utf-8"))
    protected = {p: sha(Path(p)) for p in state["protected"]}
    assert protected == state["protected"]
    followup = pd.read_csv(PUBLIC / "selection_followup.csv")
    scored = pd.read_parquet(RUN / "selection_scored.parquet")
    for row in followup.itertuples():
        sl = scored.loc[scored.date.dt.year.eq(row.year)]
        score = sl[f"{row.model}_{row.recipe}"]
        assert abs(roc_auc_score(sl.y.astype(int), score) - row.auroc) < 1e-12
        assert abs(average_precision_score(sl.y.astype(int), score) - row.ap) < 1e-12
    assert verification["event_rows_exact_match"] == 26955
    dump(PUBLIC / "verification.json", {
        "independent_label_paths_recomputed": verified_paths, "matched_LSTM_and_tabular_sample_keys": True,
        "train_labels_mature_before_cutoff": True, "selected34_order_verified": True,
        "candidate_AUROC_and_AP_recomputed": 2 * len(followup),
        "protected_sources_byte_exact": len(protected), "same_event_added_features_exact": 26955,
    })
    print("PASS", verified_paths, "independent label paths, identical SOTA keys, 34 features, frozen scores and Danny source hashes.", flush=True)


if __name__ == "__main__":
    audit()
