"""Construct the two additional features for the frozen project recommendation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["code", "date"]
ADDITIONS = ["rel_corr60_prior", "ext_taiex_dd60"]
SPEC = Path(__file__).with_name("recommendation.json")


def extra_features(quotes, keys, taiex):
    """Past-only values on explicit (code,date) keys from all required quote history."""
    if taiex.date.duplicated().any():
        raise ValueError("TAIEX dates must be unique.")
    index_close = taiex.sort_values("date").set_index("date").taiex_close.astype(float)
    if not np.isfinite(index_close).all() or not index_close.gt(0).all():
        raise ValueError("TAIEX closes must be finite and positive.")
    lagged_drawdown = (index_close / index_close.rolling(60, min_periods=60).max() - 1).shift()
    stock_groups = quotes.loc[quotes.adj_close.notna(), KEY + ["adj_close"]].groupby("code", sort=False)
    parts = []
    for code, target in keys.groupby("code", sort=False):
        stock = stock_groups.get_group(code).sort_values("date").set_index("date").adj_close.astype(float)
        market = index_close.reindex(stock.index)
        stock_change = np.log(stock / stock.shift())
        market_change = np.log(market / market.shift())
        correlation = stock_change.rolling(60, min_periods=60).corr(market_change).shift()
        values = correlation.reindex(pd.DatetimeIndex(target.date)).to_numpy()
        parts.append(target[KEY].assign(rel_corr60_prior=values))
    combined = pd.concat(parts, ignore_index=True) if parts else keys[KEY].assign(rel_corr60_prior=np.nan)
    combined["ext_taiex_dd60"] = combined.date.map(lagged_drawdown)
    return keys[KEY].merge(combined, on=KEY, how="left", validate="one_to_one").replace(
        [np.inf, -np.inf], np.nan)


def build_selected_features(quotes, taiex, events=None):
    """Full adjusted common-stock history and TWSE TAIEX closes to ordered selected features."""
    from feature32 import build_features
    base = build_features(quotes, events)
    extra = extra_features(quotes, base[KEY], taiex)
    frame = base.merge(extra, on=KEY, validate="one_to_one")
    names = json.loads(SPEC.read_text(encoding="utf-8"))["features"]
    return frame[KEY + names]
