"""K 線型態特徵的測試:不偷看未來、股票之間不互相汙染、每個型態照定義、跟一列一列照定義算的值對得上。"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

from twrisk.features import (CANDLE_FEATURES, FEATURES, MARGIN_FEATURES, PAPER_FEATURES, candle_features,
                             technical_features)

FLAGS = ["cdl_doji_prev", "cdl_hanging_man_prev", "cdl_shooting_star_prev", "cdl_bear_engulfing", "cdl_dark_cloud",
         "cdl_bear_harami", "cdl_evening_star"]


def _px(code="2330", n=400, seed=0):
    """隨機的日 K:開盤在昨收附近、有時收盤 = 開盤、有時沒有上影線或下影線、偶爾一字線,各種型態都會出現。"""
    rng = np.random.default_rng(seed)
    c = 50 * np.exp(np.cumsum(rng.normal(0, 0.025, n)))
    o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.015, n))
    o = np.where(rng.random(n) < 0.1, c, o)
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.01, n)) * (rng.random(n) > 0.3))
    low = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.01, n)) * (rng.random(n) > 0.3))
    flat = rng.random(n) < 0.03                                  # 一字線
    o, h, low = np.where(flat, c, o), np.where(flat, c, h), np.where(flat, c, low)
    return pd.DataFrame({"code": code, "date": pd.bdate_range("2021-01-04", periods=n),
                         "adj_open": o, "adj_high": h, "adj_low": low, "adj_close": c,
                         "turnover_twd": pd.array(rng.integers(1_000_000, 5_000_000, n), dtype="Int64")})


def _bars(*ohlc):
    """照順序給 (開, 高, 低, 收),每一根一天。"""
    o, h, low, c = (np.array(x, dtype=float) for x in zip(*ohlc))
    return pd.DataFrame({"code": "2330", "date": pd.bdate_range("2021-01-04", periods=len(o)),
                         "adj_open": o, "adj_high": h, "adj_low": low, "adj_close": c,
                         "turnover_twd": pd.array([1_000_000] * len(o), dtype="Int64")})


def _by_hand(px):
    """一列一列照 CANDLE_FEATURES 的文字定義算(單一股票、純 Python 迴圈)。"""
    o, h, low, c = (px[k].to_numpy(float) for k in ("adj_open", "adj_high", "adj_low", "adj_close"))
    red, black = c > o, c < o

    def bar(i):
        r = h[i] - low[i]
        if r == 0:
            return 0.0, 0.0, 0.0
        return (c[i] - o[i]) / r, (h[i] - max(o[i], c[i])) / r, (min(o[i], c[i]) - low[i]) / r

    def streak(flags, i):
        k = 0
        while k <= i and flags[i - k]:
            k += 1
        return k

    rows = []
    for i in range(len(c)):
        row = dict.fromkeys(CANDLE_FEATURES, np.nan)
        row["cdl_black_streak"] = streak(black, i)
        if i >= 4:
            row["cdl_red_5"] = red[i - 4:i + 1].sum()
        if i >= 9:
            row["cdl_red_10"] = red[i - 9:i + 1].sum()
        if i >= 1:
            b1, u1, l1 = bar(i - 1)
            r1 = h[i - 1] - low[i - 1]
            long_red1 = red[i - 1] and b1 >= 0.5
            row.update({
                "cdl_body_prev": b1, "cdl_upper_prev": u1, "cdl_lower_prev": l1,
                "cdl_red_streak_prev": streak(red, i - 1),
                "cdl_doji_prev": r1 > 0 and abs(b1) <= 0.1,
                "cdl_hanging_man_prev": r1 > 0 and l1 >= 2 * abs(b1) and u1 <= 0.1,
                "cdl_shooting_star_prev": r1 > 0 and u1 >= 2 * abs(b1) and l1 <= 0.1,
                "cdl_bear_engulfing": (red[i - 1] and black[i] and o[i] >= c[i - 1] and c[i] <= o[i - 1]
                                       and o[i] - c[i] > c[i - 1] - o[i - 1]),
                "cdl_dark_cloud": (long_red1 and black[i] and o[i] > h[i - 1]
                                   and o[i - 1] < c[i] < (o[i - 1] + c[i - 1]) / 2),
                "cdl_bear_harami": (long_red1 and max(o[i], c[i]) <= c[i - 1] and min(o[i], c[i]) >= o[i - 1]
                                    and abs(c[i] - o[i]) < c[i - 1] - o[i - 1]),
            })
        if i >= 2:
            row["cdl_gap_prev"] = o[i - 1] / c[i - 2] - 1
            row["cdl_evening_star"] = (red[i - 2] and bar(i - 2)[0] >= 0.5 and abs(bar(i - 1)[0]) <= 0.3
                                       and min(o[i - 1], c[i - 1]) > c[i - 2] and black[i]
                                       and c[i] < (o[i - 2] + c[i - 2]) / 2)
        rows.append(row)
    return pd.DataFrame(rows).astype(float)


def test_output_is_one_row_per_stock_day_with_every_feature():
    f = candle_features(pd.concat([_px("2330"), _px("2317", seed=1)]))
    assert list(f.columns) == ["code", "date", *CANDLE_FEATURES]
    assert not f.duplicated(["code", "date"]).any() and len(f) == 800
    assert not set(CANDLE_FEATURES) & (set(FEATURES) | set(MARGIN_FEATURES) | set(PAPER_FEATURES))   # 不撞名


def test_matches_the_definitions_row_by_row():
    px = _px(n=3000, seed=7)
    f = candle_features(px)
    want = _by_hand(px)
    for col in CANDLE_FEATURES:
        np.testing.assert_allclose(f[col].to_numpy(), want[col].to_numpy(), rtol=1e-12, equal_nan=True,
                                   err_msg=col)
    for col in FLAGS:                                          # 每個型態都要真的出現過,這個測試才有意義
        assert f[col].sum() >= 3, col


def test_previous_bar_is_technical_features_shifted_one_day():
    px = _px(seed=2)
    f, t = candle_features(px), technical_features(px)
    for mine, theirs in (("cdl_body_prev", "k_body"), ("cdl_upper_prev", "k_upper"), ("cdl_lower_prev", "k_lower"),
                         ("cdl_gap_prev", "gap_1")):
        np.testing.assert_array_equal(f[mine].to_numpy(), t[theirs].shift(1).to_numpy(), err_msg=mine)


def test_no_look_ahead():
    """改掉第 200 天以後的價格,第 200 天以前的特徵一個數字都不能變。"""
    px = _px()
    later = px.copy()
    later.loc[200:, ["adj_open", "adj_high", "adj_low", "adj_close"]] *= 3
    pd.testing.assert_frame_equal(candle_features(px).iloc[:200], candle_features(later).iloc[:200])


def test_stocks_do_not_bleed_into_each_other():
    alone = candle_features(_px("2330"))
    together = candle_features(pd.concat([_px("1101", seed=5), _px("2330")]))
    pd.testing.assert_frame_equal(alone.reset_index(drop=True),
                                  together[together["code"] == "2330"].reset_index(drop=True))


def test_each_pattern_on_a_textbook_example():
    base = (10.0, 10.2, 9.9, 10.1)
    long_red = (10.0, 11.1, 9.9, 11.0)                         # 實體 1.0 / 高低差 1.2

    def last(*bars):
        return candle_features(_bars(*bars)).iloc[-1]

    r = last(base, long_red, (11.2, 11.3, 9.7, 9.8))          # 開在前一天收盤之上、收在前一天開盤之下
    assert r["cdl_bear_engulfing"] == 1 and r["cdl_dark_cloud"] == 0 and r["cdl_bear_harami"] == 0
    r = last(base, long_red, (11.2, 11.3, 10.3, 10.4))        # 開在前一天最高之上、收在實體一半以下
    assert r["cdl_dark_cloud"] == 1 and r["cdl_bear_engulfing"] == 0
    r = last(base, long_red, (11.05, 11.1, 10.3, 10.4))       # 開盤沒有超過前一天最高 → 不算烏雲罩頂
    assert r["cdl_dark_cloud"] == 0
    r = last(base, long_red, (10.7, 10.8, 10.3, 10.4))        # 實體整個在前一天實體裡面
    assert r["cdl_bear_harami"] == 1 and r["cdl_bear_engulfing"] == 0
    r = last(long_red, (11.3, 11.6, 11.2, 11.35), (11.1, 11.2, 10.2, 10.3))
    assert r["cdl_evening_star"] == 1
    r = last(long_red, (11.3, 11.6, 11.2, 11.35), (11.1, 11.2, 10.6, 10.7))   # 沒跌破第一根實體的一半
    assert r["cdl_evening_star"] == 0

    r = last(base, (10.0, 10.5, 9.5, 10.02), base)            # 前一天十字線
    assert (r["cdl_doji_prev"], r["cdl_hanging_man_prev"], r["cdl_shooting_star_prev"]) == (1, 0, 0)
    r = last(base, (10.0, 10.25, 9.25, 10.2), base)           # 前一天吊人線:長下影線、幾乎沒有上影線
    assert (r["cdl_doji_prev"], r["cdl_hanging_man_prev"], r["cdl_shooting_star_prev"]) == (0, 1, 0)
    r = last(base, (10.0, 10.8, 9.75, 9.8), base)             # 前一天流星線:長上影線、幾乎沒有下影線
    assert (r["cdl_doji_prev"], r["cdl_hanging_man_prev"], r["cdl_shooting_star_prev"]) == (0, 0, 1)
    r = last(base, (10.0, 10.0, 10.0, 10.0), base)            # 前一天一字線:實體、影線都記 0,型態都不算
    assert r["cdl_body_prev"] == r["cdl_upper_prev"] == r["cdl_lower_prev"] == 0
    assert (r["cdl_doji_prev"], r["cdl_hanging_man_prev"], r["cdl_shooting_star_prev"]) == (0, 0, 0)


def test_red_and_black_counts():
    red, black, even = (10.0, 10.6, 9.9, 10.5), (10.5, 10.6, 9.9, 10.0), (10.0, 10.5, 9.5, 10.0)
    f = candle_features(_bars(red, red, red, black, black, even, black, red, red, red))
    assert f["cdl_black_streak"].tolist() == [0, 0, 0, 1, 2, 0, 1, 0, 0, 0]
    assert f["cdl_red_streak_prev"].tolist()[1:] == [1, 2, 3, 0, 0, 0, 0, 1, 2]
    assert f["cdl_red_5"].tolist()[4:] == [3, 2, 1, 1, 2, 3]   # 收盤 = 開盤不算紅 K
    assert f["cdl_red_10"].iloc[-1] == 6


def test_short_history_is_empty_not_filled():
    f = candle_features(_px(n=30))
    assert f["cdl_body_prev"].isna().sum() == 1 and f["cdl_gap_prev"].isna().sum() == 2
    assert f["cdl_red_5"].isna().sum() == 4 and f["cdl_red_10"].isna().sum() == 9
    assert f["cdl_evening_star"].isna().sum() == 2 and f["cdl_black_streak"].notna().all()


def test_days_without_a_price_are_skipped():
    px = _px(n=80)
    px.loc[30, "adj_close"] = np.nan
    f = candle_features(px)
    assert pd.Timestamp(px.loc[30, "date"]) not in set(f["date"]) and len(f) == 79


def test_needs_adjusted_prices():
    with pytest.raises(KeyError, match="adjust=True"):
        candle_features(_px().drop(columns="adj_open"))


def test_every_feature_is_documented():
    doc = (pathlib.Path(__file__).resolve().parents[1] / "docs" / "FEATURES.md").read_text(encoding="utf-8")
    assert [k for k in CANDLE_FEATURES if f"`{k}`" not in doc] == []
