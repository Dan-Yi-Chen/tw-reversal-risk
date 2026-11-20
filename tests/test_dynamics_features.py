"""方向／加速度與市場寬度(twrisk.features.dynamics):公式對得上手算的值、不偷看未來、股票之間不互相汙染。不需要資料包。"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

from twrisk.features import (BREADTH_FEATURES, DYNAMICS_FEATURES, FROZEN_66, STOCK_DYNAMICS, breadth_by_date,
                             breadth_features, dynamics_features, margin_features, stock_dynamics,
                             technical_features)

REPO = pathlib.Path(__file__).resolve().parents[1]
PRICE = ["adj_open", "adj_high", "adj_low", "adj_close"]


def _px(code="2330", n=140, seed=0, start="2021-01-04", closes=None):
    """一檔股票:還原價、成交金額、融資融券(technical_features、margin_features 要的欄位)。"""
    rng = np.random.default_rng(seed)
    c = np.asarray(closes, float) if closes is not None else 50 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    n = len(c)
    buy, sell = rng.integers(50, 300, n).astype(float), rng.integers(50, 300, n).astype(float)
    s_sell, s_buy = rng.integers(0, 40, n).astype(float), rng.integers(0, 40, n).astype(float)
    return pd.DataFrame({
        "code": code, "date": pd.bdate_range(start, periods=n),
        "adj_open": c * 0.995, "adj_high": c * 1.01, "adj_low": c * 0.99, "adj_close": c,
        "turnover_twd": pd.array(rng.integers(1_000_000, 5_000_000, n), dtype="Int64"),
        "volume_shares": rng.integers(2_000_000, 6_000_000, n).astype(float),
        "margin_balance": 5000 + np.cumsum(buy - sell), "margin_limit": 40_000.0,
        "margin_buy": buy, "margin_sell": sell,
        "short_balance": 400 + np.cumsum(s_sell - s_buy), "short_buy": s_buy, "short_sell": s_sell})


def _market(dates, close=None, lag_days=0):
    """加權指數長表(series, date, close, usable_from);lag_days > 0 = 故意做錯的對齊。"""
    dates = pd.DatetimeIndex(dates)
    close = 100 * np.exp(np.cumsum(np.random.default_rng(9).normal(0, 0.01, len(dates)))) if close is None else close
    return pd.DataFrame({"series": "TAIEX", "date": dates, "close": close,
                         "usable_from": dates + pd.to_timedelta(lag_days, unit="D")})


def _base_panel(px):
    """66 個特徵的面板(code、date 排序),手算用。"""
    p = technical_features(px).merge(margin_features(px), on=["code", "date"], how="left")
    return p.sort_values(["code", "date"]).reset_index(drop=True)


def test_names_and_counts():
    assert len(FROZEN_66) == 66 and len(STOCK_DYNAMICS) == 132 and len(BREADTH_FEATURES) == 27
    assert DYNAMICS_FEATURES == STOCK_DYNAMICS + BREADTH_FEATURES and len(set(DYNAMICS_FEATURES)) == 159
    assert not set(DYNAMICS_FEATURES) & set(FROZEN_66)


def test_frozen_66_is_the_same_list_as_the_final_model():
    pytest.importorskip("sklearn")
    pytest.importorskip("lightgbm")
    sys.path.insert(0, str(REPO / "notebooks" / "danny"))
    import margin_and_mars as mm
    assert FROZEN_66 == mm.TECH + mm.MARGIN


def test_direction_and_acceleration_match_hand_calculation():
    px = _px()
    out = stock_dynamics(px, at=px).set_index("date")
    p = _base_panel(px).set_index("date")
    d = px["date"]
    for c in ("rsi_14", "kd_d", "m_util", "ret_5"):
        for r in (40, 77, 139):
            x0, x5, x10 = p.loc[d[r], c], p.loc[d[r - 5], c], p.loc[d[r - 10], c]
            assert out.loc[d[r], f"{c}_d5"] == pytest.approx(x0 - x5, nan_ok=True)
            assert out.loc[d[r], f"{c}_a5"] == pytest.approx((x0 - x5) - (x5 - x10), nan_ok=True)
    assert out.iloc[:10][STOCK_DYNAMICS].isna().all().all()                   # 前面不到 10 天:空值


def test_counts_the_stocks_own_trading_days():
    """停牌缺的日子不算:5 天前 = 那檔股票往前數第 5 個有價格的日子,不是日曆上的 5 個交易日前。"""
    px = _px(n=60)
    gap = px.drop(index=range(30, 33)).reset_index(drop=True)                 # 停牌 3 天
    out = stock_dynamics(gap, at=gap).set_index("date")
    p = _base_panel(gap).set_index("date")
    d = gap["date"]
    r = 35                                                                     # 往前 5 列跨過停牌的那 3 天
    assert out.loc[d[r], "rsi_14_d5"] == pytest.approx(p.loc[d[r], "rsi_14"] - p.loc[d[r - 5], "rsi_14"])


def test_no_look_ahead():
    """改掉第 100 天以後的價格、融資融券與加權指數,第 100 天以前的新特徵一個數字都不能變。"""
    px = pd.concat([_px("2330"), _px("2317", seed=1), _px("1101", seed=2)], ignore_index=True)
    mk = _market(px["date"].unique())
    later, mk_later = px.copy(), mk.copy()
    cut = pd.bdate_range("2021-01-04", periods=140)[100]
    late = later["date"] > cut
    later.loc[late, PRICE] *= 3
    later.loc[late, "margin_balance"] *= 2
    mk_later.loc[mk_later["date"] > cut, "close"] *= 2
    keys = px[px["date"] <= cut][["code", "date"]]
    a = dynamics_features(px, at=keys, market=mk)
    b = dynamics_features(later, at=keys, market=mk_later)
    pd.testing.assert_frame_equal(a, b)


def test_stocks_do_not_bleed_into_each_other():
    alone = stock_dynamics(_px("2330"), at=_px("2330"))
    both = pd.concat([_px("1101", seed=5), _px("2330")], ignore_index=True)
    together = stock_dynamics(both, at=both)
    pd.testing.assert_frame_equal(alone.reset_index(drop=True),
                                  together[together["code"] == "2330"].reset_index(drop=True))


def test_breadth_known_values():
    """三檔:一檔天天漲、一檔天天跌、一檔漲跌交替 → 家數、比例都算得出來。"""
    n = 80
    up = _px("1", closes=100 * 1.01 ** np.arange(n))
    down = _px("2", closes=100 * 0.99 ** np.arange(n))
    zig = _px("3", closes=100 * np.where(np.arange(n) % 2 == 0, 1.0, 1.02))
    px = pd.concat([up, down, zig], ignore_index=True)
    days = pd.bdate_range("2021-01-04", periods=n)
    tx = 100 * 1.002 ** np.arange(n)
    b = breadth_by_date(px, _market(days, tx))
    t = days[70]
    # 第 1 天以後:每天 1 檔漲、1 檔跌,交替那檔在單數天漲、雙數天跌
    adv = np.array([1 + (i % 2 == 1) for i in range(n)])
    dec = np.array([1 + (i % 2 == 0) for i in range(n)])
    i = 70
    assert b.loc[t, "mkt_adr10"] == pytest.approx(adv[i - 9:i + 1].sum() / dec[i - 9:i + 1].sum())
    assert b.loc[t, "mkt_dec_ratio5"] == pytest.approx((dec[i - 4:i + 1] / 3).mean())
    assert b.loc[t, "mkt_taiex_ret5"] == pytest.approx(1.002 ** 5 - 1)
    assert b.loc[t, "mkt_taiex_gap20"] == pytest.approx(tx[i] / tx[i - 19:i + 1].mean() - 1)
    # 站上自己 20 日均線的比例、60 日新高比例 − 新低比例(收盤剛好等於 60 日最高 / 最低也算)
    series = [s["adj_close"].to_numpy() for s in (up, down, zig)]
    above = np.mean([s[i] > s[i - 19:i + 1].mean() for s in series])
    nh = np.mean([s[i] >= s[i - 59:i + 1].max() for s in series])
    nl = np.mean([s[i] <= s[i - 59:i + 1].min() for s in series])
    assert b.loc[t, "mkt_above_ma20"] == pytest.approx(above) and above == pytest.approx(1 / 3)
    assert b.loc[t, "mkt_nh_nl60"] == pytest.approx(nh - nl) and nh - nl == pytest.approx(1 / 3 - 2 / 3)
    # 方向、加速度:市場交易日上的 5 天差
    for c in ("mkt_adr10", "mkt_taiex_gap20"):
        assert b.loc[t, f"{c}_d5"] == pytest.approx(b.loc[t, c] - b.loc[days[i - 5], c])
        assert b.loc[t, f"{c}_a5"] == pytest.approx(b.loc[t, f"{c}_d5"] - b.loc[days[i - 5], f"{c}_d5"])


def test_same_value_for_every_stock_on_a_day():
    px = pd.concat([_px("2330"), _px("2317", seed=1)], ignore_index=True)
    f = breadth_features(px, at=px, market=_market(px["date"].unique()))
    assert list(f.columns) == ["code", "date", *BREADTH_FEATURES]
    assert (f.groupby("date")[BREADTH_FEATURES].nunique(dropna=False) <= 1).all().all()


def test_taiex_must_be_usable_the_same_day():
    px = _px()
    with pytest.raises(ValueError, match="usable_from"):
        breadth_by_date(px, _market(px["date"], lag_days=1))


def test_dynamics_features_one_row_per_requested_key():
    px = pd.concat([_px("2330"), _px("2317", seed=1)], ignore_index=True)
    keys = px.sample(50, random_state=0)[["code", "date"]]
    f = dynamics_features(px, at=keys, market=_market(px["date"].unique()))
    assert list(f.columns) == ["code", "date", *DYNAMICS_FEATURES] and len(f) == 50
    pd.testing.assert_frame_equal(f[["code", "date"]], keys.reset_index(drop=True))
    with pytest.raises(KeyError):
        stock_dynamics(px, at=pd.DataFrame({"code": ["9999"], "date": [px["date"].iloc[0]]}))
