"""技術指標特徵的測試:不偷看未來、股票之間不互相汙染、公式對得上手算的值。"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

from twrisk.features import FEATURES, technical_features


def _px(code="2330", closes=None, n=120, seed=0, start="2021-01-04"):
    rng = np.random.default_rng(seed)
    c = np.asarray(closes, dtype=float) if closes is not None else 50 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    n = len(c)
    return pd.DataFrame({"code": code, "date": pd.bdate_range(start, periods=n),
                         "adj_open": c * 0.995, "adj_high": c * 1.01, "adj_low": c * 0.99, "adj_close": c,
                         "turnover_twd": pd.array(rng.integers(1_000_000, 5_000_000, n), dtype="Int64")})


def test_output_is_one_row_per_stock_day_with_every_feature():
    f = technical_features(pd.concat([_px("2330"), _px("2317", seed=1)]))
    assert list(f.columns) == ["code", "date", *FEATURES]
    assert not f.duplicated(["code", "date"]).any() and len(f) == 240


def test_no_look_ahead():
    """改掉第 80 天以後的價格,第 80 天以前的特徵一個數字都不能變。"""
    px = _px()
    later = px.copy()
    later.loc[80:, ["adj_open", "adj_high", "adj_low", "adj_close"]] *= 3
    a, b = technical_features(px), technical_features(later)
    pd.testing.assert_frame_equal(a.iloc[:80], b.iloc[:80])


def test_stocks_do_not_bleed_into_each_other():
    alone = technical_features(_px("2330"))
    together = technical_features(pd.concat([_px("1101", seed=5), _px("2330")]))
    pd.testing.assert_frame_equal(alone.reset_index(drop=True),
                                  together[together["code"] == "2330"].reset_index(drop=True))


def test_known_values():
    rising = technical_features(_px(closes=np.linspace(10, 30, 80))).iloc[-1]
    assert rising["rsi_14"] == 100 and rising["williams_r_14"] > -20      # 超買區(最高價比收盤高 1%,不會剛好 0)
    assert rising["high_gap_60"] < 0 and rising["bb_pct_b"] > 0.5 and rising["macd"] > 0
    assert rising["ret_5"] == pytest.approx(30 / np.linspace(10, 30, 80)[-6] - 1)
    flat = technical_features(_px(closes=[20.0] * 80)).iloc[-1]
    assert flat["ma_gap_20"] == 0 and flat["ret_20"] == 0 and flat["rsi_14"] == 50
    assert np.isnan(flat["bb_pct_b"])                           # 沒有波動,通道寬度是 0


def test_bearish_divergence():
    """急漲到 80 → 拉回 → 慢慢震盪到 81:價格創新高,但 RSI、MACD、K 都比前一個高點低。"""
    c = np.r_[np.full(45, 50.0), np.linspace(50, 80, 16)[1:], np.linspace(80, 72, 8)[1:],
              [73, 74.5, 74, 76, 75.5, 78, 77.5, 81.0], [80.5, 80.0]]
    last = technical_features(_px(closes=c)).iloc[-1]          # 最近高點 81(第 74 列),前一個高點 80(第 59 列)
    assert last["price_hh_20"] == pytest.approx(81 / 80 - 1)
    assert last["div_rsi_20"] < 0 and last["div_macd_20"] < 0 and last["div_kd_20"] < 0
    assert last["bear_div_count"] >= 3
    flat = technical_features(_px(closes=[20.0] * 80)).iloc[-1]
    assert flat["price_hh_20"] == 0 and flat["bear_div_count"] == 0     # 沒創高就不算背離


def test_short_history_is_empty_not_filled():
    f = technical_features(_px(n=30))
    assert f["ma_gap_60"].isna().all() and f["ma_gap_20"].notna().sum() == 11
    assert f["price_hh_20"].notna().sum() == 6                  # 兩個高點要回看 25 天


def test_days_without_a_price_are_skipped():
    """只有零股成交的日子沒有價格,不算一天(跟標籤一樣):隔天的 1 日報酬比的是再前一天。"""
    px = _px(n=40)
    px.loc[30, "adj_close"] = np.nan
    f = technical_features(px)
    assert pd.Timestamp(px.loc[30, "date"]) not in set(f["date"])
    row = f[f["date"] == px.loc[31, "date"]].iloc[0]
    assert row["ret_1"] == pytest.approx(px.loc[31, "adj_close"] / px.loc[29, "adj_close"] - 1)


def test_needs_adjusted_prices():
    with pytest.raises(KeyError, match="adjust=True"):
        technical_features(_px().drop(columns="adj_close"))


def test_every_feature_is_documented():
    doc = (pathlib.Path(__file__).resolve().parents[1] / "docs" / "FEATURES.md").read_text(encoding="utf-8")
    assert [k for k in FEATURES if f"`{k}`" not in doc] == []
