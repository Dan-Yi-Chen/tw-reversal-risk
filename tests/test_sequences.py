"""LSTM 序列的測試:只用到預測日(t+1)收盤為止的資料、股票之間不互相汙染、未來的除權息不影響(合成資料)。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from twrisk.sequences import SEQ_CHANNELS, SEQ_LEN, event_sequences

PRICE = ["adj_open", "adj_high", "adj_low", "adj_close"]


def _px(code="2330", n=200, seed=0, start="2021-01-04"):
    rng = np.random.default_rng(seed)
    c = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.01, n))
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.01, n)))
    low = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.01, n)))
    return pd.DataFrame({"code": code, "date": pd.bdate_range(start, periods=n),
                         "adj_open": o, "adj_high": h, "adj_low": low, "adj_close": c,
                         "turnover_twd": pd.array(rng.integers(1_000_000, 50_000_000, n), dtype="Int64")})


def _market():
    return pd.concat([_px("1101", seed=1), _px("2330", seed=2), _px("6488", n=120, seed=3, start="2021-03-01")],
                     ignore_index=True)


def _events(px):
    """每檔挑幾天當預測日,包含歷史不夠 60 天的、最後一天的。"""
    pick = []
    for _, g in px.groupby("code"):
        pick += [g.iloc[i] for i in (3, 59, 60, 100, len(g) - 1)]
    return pd.DataFrame(pick)[["code", "date"]].reset_index(drop=True)


def test_shape_and_alignment():
    px = _market()
    ev = _events(px)
    X, info = event_sequences(px, ev)
    assert X.shape == (len(ev), SEQ_LEN, len(SEQ_CHANNELS)) and X.dtype == np.float32
    pd.testing.assert_frame_equal(info[["code", "date"]], ev)
    assert np.all(X[:, -1, SEQ_CHANNELS.index("close")] == 0)      # 最後一天 = 預測日,收盤除以自己


def test_last_step_is_the_prediction_day():
    px = _market()
    ev = _events(px)
    X, _ = event_sequences(px, ev)
    row = ev.merge(px, on=["code", "date"])
    for k, col in enumerate(PRICE):
        np.testing.assert_allclose(X[:, -1, k], np.log(row[col] / row["adj_close"]), rtol=1e-5, atol=1e-6)


def test_uses_nothing_after_the_prediction_day():
    """🔴 每個事件:把預測日之後的資料整個丟掉再算一次,序列要一模一樣。"""
    px = _market()
    ev = _events(px)
    X, _ = event_sequences(px, ev)
    for i, (code, date) in enumerate(ev.itertuples(index=False)):
        cut = px[px["date"] <= date]
        X_cut, _ = event_sequences(cut, ev.iloc[[i]])
        np.testing.assert_array_equal(X_cut[0], X[i], err_msg=f"{code} {date:%Y-%m-%d}")


def test_future_prices_can_be_anything():
    """每個事件:預測日隔天起的價量全部改成亂數,序列不能變。"""
    px = _market()
    ev = _events(px)
    X, _ = event_sequences(px, ev)
    rng = np.random.default_rng(9)
    for i, (code, date) in enumerate(ev.itertuples(index=False)):
        later = px.copy()
        after = later["date"] > date
        later.loc[after, PRICE] *= rng.uniform(0.2, 5.0, (after.sum(), 1))
        later.loc[after, "turnover_twd"] = rng.integers(1, 10**9, after.sum())
        np.testing.assert_array_equal(event_sequences(later, ev.iloc[[i]])[0][0], X[i],
                                      err_msg=f"{code} {date:%Y-%m-%d}")


def test_future_corporate_action_does_not_change_sequences():
    """t+1 之後才除權息:還原價會把之前整段乘上一個比例。序列是除以 t+1 收盤的比值,不能變。"""
    px = _market()
    ev = _events(px)
    when = pd.Timestamp("2021-06-01")
    ev = ev[ev["date"] < when].reset_index(drop=True)
    adjusted = px.copy()
    adjusted.loc[adjusted["date"] < when, PRICE] *= 0.83                 # 除息 17%
    np.testing.assert_allclose(event_sequences(px, ev)[0], event_sequences(adjusted, ev)[0], rtol=0, atol=1e-6)


def test_short_history_is_padded_with_nan_and_stocks_do_not_mix():
    px = _market()
    first = px[px["code"] == "6488"].iloc[[3]][["code", "date"]]       # 6488 的第 4 天,前面接的是 2330 的資料
    X, info = event_sequences(px, first)
    assert info["n_days"].iloc[0] == 4
    assert np.isnan(X[0, :-4]).all() and not np.isnan(X[0, -4:]).any()
    alone, _ = event_sequences(px[px["code"] == "6488"], first)
    np.testing.assert_array_equal(alone, X)


def test_turnover_is_log_relative_to_window_mean():
    px = _px(n=80)
    ev = px.iloc[[79]][["code", "date"]]
    X, _ = event_sequences(px, ev)
    lt = np.log1p(px["turnover_twd"].to_numpy(float)[-SEQ_LEN:])
    np.testing.assert_allclose(X[0, :, 4], lt - lt.mean(), rtol=0, atol=1e-5)


def test_missing_turnover_stays_empty():
    px = _px(n=80)
    px.loc[70, "turnover_twd"] = pd.NA                                   # 資料包裡有十幾列沒有成交量
    X, _ = event_sequences(px, px.iloc[[79]][["code", "date"]])
    vol = X[0, :, 4]
    assert np.isnan(vol[70 - 20]) and np.isfinite(np.delete(vol, 70 - 20)).all()
    assert abs(np.nanmean(vol)) < 1e-5                                    # 平均只算有值的天


def test_days_without_a_price_are_skipped():
    px = _px(n=80)
    gap = px.copy()
    gap.loc[40, PRICE] = np.nan                                          # 只有零股成交的日子
    ev = px.iloc[[79]][["code", "date"]]
    X_gap, info = event_sequences(gap, ev)
    X_ref, _ = event_sequences(px.drop(index=40), ev)
    np.testing.assert_array_equal(X_gap, X_ref)
    assert info["n_days"].iloc[0] == SEQ_LEN


def test_length_option():
    px = _market()
    ev = _events(px)
    X20, _ = event_sequences(px, ev, length=20)
    X60, _ = event_sequences(px, ev)
    np.testing.assert_allclose(X20[:, :, :4], X60[:, -20:, :4])         # 價格一樣;量是減自己視窗的平均


def test_unknown_event_and_missing_columns_raise():
    px = _px()
    with pytest.raises(ValueError, match="找不到"):
        event_sequences(px, pd.DataFrame({"code": ["9999"], "date": [px["date"].iloc[10]]}))
    with pytest.raises(KeyError, match="還原"):
        event_sequences(px.drop(columns=["adj_open"]), px[["code", "date"]].head(1))
