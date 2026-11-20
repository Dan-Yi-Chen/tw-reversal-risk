"""Verify and extend cached benchmark observations with the frozen two TAIEX features."""
from pathlib import Path

import numpy as np
import pandas as pd
from .common import EXTERNAL, FROZEN, PUBLIC, RUN, dump, sha
from .selected_features import ADDITIONS, KEY, extra_features


def augment():
    prices = pd.read_parquet(FROZEN / "prices_through2026.parquet", columns=KEY + ["adj_close"])
    taiex = pd.read_parquet(EXTERNAL / "sources/taiex_daily.parquet")
    names = ("main_common", "kang_daily", "kang_acute_diagnostic")
    frames = {name: pd.read_parquet(RUN / f"{name}.parquet") for name in names}
    old = pd.read_parquet(EXTERNAL / "new_features.parquet", columns=KEY + ADDITIONS)
    keys = pd.concat([old[KEY], *(f[KEY] for f in frames.values())], ignore_index=True).drop_duplicates()
    calculated = extra_features(prices, keys, taiex)
    check = old.merge(calculated, on=KEY, suffixes=("_old", "_new"), validate="one_to_one")
    for name in ADDITIONS:
        np.testing.assert_array_equal(check[name + "_old"], check[name + "_new"])
    cutoff = pd.Timestamp("2025-06-18")
    probe = keys.loc[keys.date.between("2025-01-01", cutoff) & keys.code.isin(["2330", "2317", "2454"])]
    assert not probe.empty
    prefix = extra_features(prices.loc[prices.date.le(cutoff)], probe, taiex.loc[taiex.date.le(cutoff)])
    baseline = probe.merge(calculated, on=KEY, validate="one_to_one")
    pd.testing.assert_frame_equal(baseline, prefix, check_exact=True)
    for name, frame in frames.items():
        if all(c in frame for c in ADDITIONS):
            original = frame[ADDITIONS]
            joined = frame[KEY].merge(calculated, on=KEY, validate="one_to_one")
            pd.testing.assert_frame_equal(original.reset_index(drop=True), joined[ADDITIONS], check_exact=True)
            continue
        enriched = frame.merge(calculated, on=KEY, validate="one_to_one")
        target = RUN / f"{name}.parquet"
        temp = RUN / f"{name}_verified.parquet"
        enriched.to_parquet(temp, index=False)
        temp.replace(target)
    dump(PUBLIC / "selected_feature_verification.json", {
        "event_rows_exact_match": len(check), "prefix_rows_exact_match": len(probe),
        "taiex_source_sha256": sha(EXTERNAL / "sources/taiex_daily.parquet"),
        "stock_quotes_sha256": sha(FROZEN / "prices_through2026.parquet"),
        "calculated_stock_days": len(calculated),
    })
    print("Derived features equal archived values on", len(check), "event rows.", flush=True)


if __name__ == "__main__":
    augment()
