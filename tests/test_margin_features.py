"""融資融券特徵的測試:不偷看未來、股票之間不互相汙染、比例不受股票分割影響、公式對得上手算的值。"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

from twrisk.features import MARGIN_FEATURES, margin_features

SHARE_COLS = ["volume_shares", "margin_balance", "margin_limit", "margin_buy", "margin_sell",
              "short_balance", "short_buy", "short_sell"]


def _px(code="2330", n=120, seed=0):
    rng = np.random.default_rng(seed)
    buy, sell = rng.integers(50, 300, n).astype(float), rng.integers(50, 300, n).astype(float)
    s_sell, s_buy = rng.integers(0, 40, n).astype(float), rng.integers(0, 40, n).astype(float)
    return pd.DataFrame({
        "code": code, "date": pd.bdate_range("2021-01-04", periods=n),
        "adj_close": 50 * np.exp(np.cumsum(rng.normal(0, 0.02, n))),
        "volume_shares": rng.integers(2_000_000, 6_000_000, n).astype(float),
        "margin_balance": 5000 + np.cumsum(buy - sell), "margin_limit": 40_000.0,
        "margin_buy": buy, "margin_sell": sell,
        "short_balance": 400 + np.cumsum(s_sell - s_buy), "short_buy": s_buy, "short_sell": s_sell})


def test_output_is_one_row_per_stock_day_with_every_feature():
    f = margin_features(pd.concat([_px("2330"), _px("2317", seed=1)]))
    assert list(f.columns) == ["code", "date", *MARGIN_FEATURES]
    assert not f.duplicated(["code", "date"]).any() and len(f) == 240


def test_no_look_ahead():
    """改掉第 80 天以後的融資融券,第 80 天以前的特徵一個數字都不能變。"""
    px = _px()
    later = px.copy()
    later.loc[80:, SHARE_COLS[1:]] *= 3
    pd.testing.assert_frame_equal(margin_features(px).iloc[:80], margin_features(later).iloc[:80])


def test_stocks_do_not_bleed_into_each_other():
    alone = margin_features(_px("2330"))
    together = margin_features(pd.concat([_px("1101", seed=5), _px("2330")]))
    pd.testing.assert_frame_equal(alone.reset_index(drop=True),
                                  together[together["code"] == "2330"].reset_index(drop=True))


def test_known_values():
    px = _px()
    f, r = margin_features(px), 100
    assert f.loc[r, "m_util"] == pytest.approx(px.loc[r, "margin_balance"] / 40_000 * 100)
    assert f.loc[r, "m_util_chg_5"] == pytest.approx((px.loc[r, "margin_balance"] - px.loc[r - 5, "margin_balance"]) / 400)
    w = px.loc[r - 4:r]
    assert f.loc[r, "m_net_buy_5"] == pytest.approx((w["margin_buy"] - w["margin_sell"]).sum() * 1000 / w["volume_shares"].sum())
    assert f.loc[r, "s_net_sell_5"] == pytest.approx((w["short_sell"] - w["short_buy"]).sum() * 1000 / w["volume_shares"].sum())
    assert f.loc[r, "s_ratio"] == pytest.approx(px.loc[r, "short_balance"] / px.loc[r, "margin_balance"] * 100)
    assert f.loc[r, "m_buy_ratio"] == pytest.approx(px.loc[r, "margin_buy"] * 1000 / px.loc[r, "volume_shares"])
    assert f["m_net_buy_20"].notna().sum() == 120 - 19 and f["m_util_chg_20"].notna().sum() == 120 - 20


def test_not_eligible_for_margin():
    px = _px()
    px.loc[50:, "margin_limit"] = 0.0
    f = margin_features(px)
    assert (f.loc[50:, "m_eligible"] == 0).all() and f.loc[50:, "m_util"].isna().all()
    assert (f.loc[:49, "m_eligible"] == 1).all()


def test_ratios_ignore_a_stock_split():
    """面額 10 元改 1 元:從某天起所有張數、股數都變 10 倍。同一天的比例不能跟著跳。"""
    px = _px()
    split = px.copy()
    split.loc[60:, SHARE_COLS] *= 10
    a, b = margin_features(px), margin_features(split)
    for col in ("m_util", "m_util_chg_5", "m_util_chg_20", "m_buy_ratio", "s_ratio", "s_ratio_chg_5"):
        pd.testing.assert_series_equal(a[col], b[col], check_names=False, rtol=1e-12)


def test_days_without_a_price_are_skipped():
    px = _px()
    px.loc[30, "adj_close"] = np.nan
    f = margin_features(px)
    assert pd.Timestamp(px.loc[30, "date"]) not in set(f["date"])
    row = f[f["date"] == px.loc[31, "date"]].iloc[0]
    assert row["m_util_chg_5"] == pytest.approx((px.loc[31, "margin_balance"] - px.loc[25, "margin_balance"]) / 400)


def test_needs_margin_columns():
    with pytest.raises(KeyError, match="with_margin=True"):
        margin_features(_px().drop(columns="margin_limit"))


def test_every_feature_is_documented():
    doc = (pathlib.Path(__file__).resolve().parents[1] / "docs" / "FEATURES.md").read_text(encoding="utf-8")
    assert [k for k in MARGIN_FEATURES if f"`{k}`" not in doc] == []
