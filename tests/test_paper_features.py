"""SOTA 論文指標(一目均衡表、Stochastic RSI、CMF、長天期 EMA)的測試:不偷看未來、股票之間不互相汙染、
公式對得上另外照定義算的值。"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

from twrisk.features import FEATURES, PAPER_FEATURES, paper_features, technical_features


def _px(code="2330", closes=None, n=320, seed=0, high=1.01, low=0.99):
    rng = np.random.default_rng(seed)
    c = np.asarray(closes, dtype=float) if closes is not None else 50 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    n = len(c)
    return pd.DataFrame({"code": code, "date": pd.bdate_range("2021-01-04", periods=n),
                         "adj_open": c * 0.995, "adj_high": c * high, "adj_low": c * low, "adj_close": c,
                         "turnover_twd": pd.array(rng.integers(1_000_000, 5_000_000, n), dtype="Int64")})


def test_output_is_one_row_per_stock_day_with_every_feature():
    f = paper_features(pd.concat([_px("2330"), _px("2317", seed=1)]))
    assert list(f.columns) == ["code", "date", *PAPER_FEATURES]
    assert not f.duplicated(["code", "date"]).any() and len(f) == 640
    assert not set(PAPER_FEATURES) & set(FEATURES)             # 不跟原本的技術指標撞名


def test_no_look_ahead():
    """改掉第 260 天以後的價格,第 260 天以前的特徵一個數字都不能變(先行帶也一樣)。"""
    px = _px()
    later = px.copy()
    later.loc[260:, ["adj_open", "adj_high", "adj_low", "adj_close"]] *= 3
    pd.testing.assert_frame_equal(paper_features(px).iloc[:260], paper_features(later).iloc[:260])


def test_stocks_do_not_bleed_into_each_other():
    alone = paper_features(_px("2330"))
    together = paper_features(pd.concat([_px("1101", seed=5), _px("2330")]))
    pd.testing.assert_frame_equal(alone.reset_index(drop=True),
                                  together[together["code"] == "2330"].reset_index(drop=True))


def test_matches_the_textbook_definitions():
    """另外照定義一步一步算(單一股票、純 pandas),每一欄都要對得上。"""
    px = _px(seed=3)
    f = paper_features(px)
    h, low, c, amt = px["adj_high"], px["adj_low"], px["adj_close"], px["turnover_twd"].astype(float)

    def mid(n):
        return (h.rolling(n).max() + low.rolling(n).min()) / 2

    conv, base = mid(9), mid(26)
    want = {"ichi_conv_gap": c / conv - 1, "ichi_base_gap": c / base - 1,
            "ichi_span_a_gap": c / ((conv + base) / 2).shift(26) - 1, "ichi_span_b_gap": c / mid(52).shift(26) - 1}
    rsi = technical_features(px)["rsi_14"]
    stoch = (rsi - rsi.rolling(14).min()) / (rsi.rolling(14).max() - rsi.rolling(14).min()) * 100
    want["stoch_rsi_k"] = stoch.rolling(3).mean()
    want["stoch_rsi_d"] = want["stoch_rsi_k"].rolling(3).mean()
    place = ((c - low) - (h - c)) / (h - low)
    want["cmf_20"] = (place * amt).rolling(20).sum() / amt.rolling(20).sum()
    for n in (120, 240):
        want[f"ema_gap_{n}"] = c / c.ewm(span=n, adjust=False, min_periods=n).mean() - 1
    for col, w in want.items():
        np.testing.assert_allclose(f[col].to_numpy(), w.to_numpy(), rtol=1e-10, equal_nan=True, err_msg=col)
    assert f[list(PAPER_FEATURES)].iloc[-1].notna().all()


def test_known_values():
    flat = paper_features(_px(closes=[20.0] * 300)).iloc[-1]
    for col in ("ema_gap_240", "ichi_conv_gap", "ichi_span_b_gap"):
        assert flat[col] == pytest.approx(0, abs=1e-12)
    assert flat["cmf_20"] == pytest.approx(0, abs=1e-12)        # 收盤剛好在高低中間
    assert np.isnan(flat["stoch_rsi_k"])                        # RSI 一直是 50,沒有高低差
    rising = paper_features(_px(closes=np.linspace(10, 30, 300))).iloc[-1]
    assert rising["ichi_span_a_gap"] > rising["ichi_base_gap"] > rising["ichi_conv_gap"] > 0
    assert rising["ema_gap_240"] > rising["ema_gap_120"] > 0
    at_high = paper_features(_px(closes=[20.0] * 40, high=1.0)).iloc[-1]
    assert at_high["cmf_20"] == pytest.approx(1)                # 天天收在最高價


def test_short_history_is_empty_not_filled():
    f = paper_features(_px(n=100))
    assert f["ema_gap_120"].isna().all() and f["ema_gap_240"].isna().all()
    assert f["ichi_span_b_gap"].notna().sum() == 100 - 51 - 26     # 52 天才有先行帶 B,再往後畫 26 天


def test_days_without_a_price_are_skipped():
    px = _px(n=80)
    px.loc[30, "adj_close"] = np.nan
    f = paper_features(px)
    assert pd.Timestamp(px.loc[30, "date"]) not in set(f["date"]) and len(f) == 79


def test_needs_adjusted_prices():
    with pytest.raises(KeyError, match="adjust=True"):
        paper_features(_px().drop(columns="adj_close"))


def test_every_feature_is_documented():
    doc = (pathlib.Path(__file__).resolve().parents[1] / "docs" / "FEATURES.md").read_text(encoding="utf-8")
    assert [k for k in PAPER_FEATURES if f"`{k}`" not in doc] == []
