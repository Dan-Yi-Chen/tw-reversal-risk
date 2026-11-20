"""事件、兩套標籤與時間切分的測試(合成資料,不需要下載資料)。

每一條規則都對應題目定義裡的一句話;規則被改壞時,這裡要能抓到。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from twrisk.labels import KANG_KIM, MAIN, find_events, make_labels
from twrisk.splits import final_split, walk_forward


def _px(closes, code="1111", start="2020-01-02", highs=None, lows=None):
    closes = np.asarray(closes, float)
    dates = pd.bdate_range(start, periods=len(closes))
    return pd.DataFrame({
        "code": code, "date": dates, "adj_close": closes,
        "adj_high": closes if highs is None else np.asarray(highs, float),
        "adj_low": closes if lows is None else np.asarray(lows, float),
    })


def _rally(after, *, base=100.0, peak=116.0, first=115.0):
    """6 天平盤 → 5 天漲到 peak(第 t 天)→ 第一根收跌到 first(t+1)→ 之後走 after。"""
    up = np.linspace(base, peak, 6)[1:]
    return [base] * 6 + list(up) + [first] + list(after)


def _label_at_event(px, rule, **kw):
    ev = find_events(px)
    assert len(ev) == 1
    return make_labels(px, rule, at=ev, **kw).iloc[0]


# ---------------------------------------------------------------- 事件
def test_event_needs_rise_high_and_first_down():
    px = _px(_rally([115.0] * 30))
    ev = find_events(px)
    assert len(ev) == 1
    e = ev.iloc[0]
    assert e["date"] == px["date"].iloc[11]           # 預測日 = 第一根下跌那天
    assert e["peak_date"] == px["date"].iloc[10]
    assert e["rise_5d"] == pytest.approx(0.16)
    assert e["first_drop"] == pytest.approx(115 / 116 - 1)


def test_no_event_when_rise_below_15pct():
    assert find_events(_px(_rally([113.0] * 30, peak=114.0, first=113.0))).empty


def test_no_event_when_next_day_is_up():
    assert find_events(_px(_rally([117.0] * 30, first=117.0))).empty


def test_rise_threshold_option_for_sensitivity_analysis():
    px = _px(_rally([113.0] * 30, peak=114.0, first=113.0))         # 漲 14%
    assert find_events(px).empty                                     # 主標籤的門檻 15%:不算
    ev = find_events(px, rise=0.10)
    assert len(ev) == 1 and ev["rise_5d"].iloc[0] == pytest.approx(0.14)
    assert find_events(_px(_rally([115.0] * 30)), rise=0.20).empty   # 漲 16% 不到 20%
    pd.testing.assert_frame_equal(find_events(_px(_rally([115.0] * 30)), rise=0.15),
                                  find_events(_px(_rally([115.0] * 30))))


def test_event_window_does_not_cross_stocks():
    a = _px([200.0] * 20, code="1111")
    b = _px([100.0, 116.0, 115.0] + [115.0] * 30, code="2222")   # 前面不到 5 天,不能拿上一檔來湊
    assert find_events(pd.concat([a, b])).empty


# ---------------------------------------------------------------- 主標籤
def test_main_fell_first():
    r = _label_at_event(_px(_rally([110.0, 105.0, 103.0, 120.0] + [120.0] * 20)), MAIN)
    assert (r["y"], r["outcome"], r["hit_day"]) == (1, "fell_first", 3)    # 103 ≤ 0.9 × 115


def test_main_exactly_on_the_line_counts():
    r = _label_at_event(_px(_rally([115 * 0.9] + [115.0] * 20)), MAIN)
    assert (r["y"], r["outcome"], r["hit_day"]) == (1, "fell_first", 1)


def test_main_rose_first():
    r = _label_at_event(_px(_rally([120.0, 127.0] + [127.0] * 20)), MAIN)
    assert (r["y"], r["outcome"], r["hit_day"]) == (0, "rose_first", 2)    # 127 ≥ 1.1 × 115


@pytest.mark.parametrize("last,y,outcome", [(115.0, 1, "neither_lower"), (116.0, 0, "neither_higher")])
def test_main_neither_uses_day_20(last, y, outcome):
    r = _label_at_event(_px(_rally([112.0] * 19 + [last] + [200.0] * 5)), MAIN)
    assert (r["y"], r["outcome"]) == (y, outcome)
    assert pd.isna(r["hit_day"])


def test_main_uses_closes_not_intraday_lows():
    path = [112.0] * 25
    lows = [100.0] * 11 + [115.0] + [100.0] * 25          # 盤中跌破 −10%,收盤沒有
    r = _label_at_event(_px(_rally(path), lows=lows), MAIN)
    assert r["outcome"] == "neither_lower"


# ---------------------------------------------------------------- SOTA 標籤
def test_kang_kim_uses_intraday_highs():
    path = [116.0] * 35
    highs = [100.0] * 11 + [115.0] + [126.0] + [116.0] * 34    # 盤中碰到 +9%(125.35),收盤沒有
    r = _label_at_event(_px(_rally(path), highs=highs), KANG_KIM)
    assert (r["y"], r["outcome"], r["hit_day"]) == (0, "take_profit", 1)


def test_kang_kim_same_day_double_hit_is_time_limit():
    path = [115.0] * 35
    highs = [100.0] * 11 + [115.0] + [130.0] + [115.0] * 34
    lows = [100.0] * 11 + [115.0] + [100.0] + [115.0] * 34
    r = _label_at_event(_px(_rally(path), highs=highs, lows=lows), KANG_KIM)
    assert (r["y"], r["outcome"]) == (2, "time_limit")


def test_kang_kim_horizon_is_29_days():
    hit_on_30 = _rally([115.0] * 29 + [90.0] + [90.0] * 5)
    assert _label_at_event(_px(hit_on_30), KANG_KIM)["outcome"] == "time_limit"
    hit_on_29 = _rally([115.0] * 28 + [90.0] + [90.0] * 6)
    assert _label_at_event(_px(hit_on_29), KANG_KIM)["outcome"] == "stop_loss"


def test_every_day_labeling_starts_from_that_days_close():
    px = _px([100.0] * 3 + [110.0] + [110.0] * 30)
    lab = make_labels(px, KANG_KIM)
    assert lab.iloc[0]["outcome"] == "take_profit"         # 110 ≥ 1.09 × 100,第 3 天
    assert lab.iloc[0]["hit_day"] == 3


# ---------------------------------------------------------------- 時間
def test_incomplete_window_has_no_label():
    r = _label_at_event(_px(_rally([115.0] * 10)), MAIN)    # 只剩 10 天,不滿 20 天
    assert pd.isna(r["y"]) and pd.isna(r["label_end"])


def test_label_end_is_last_day_looked_at():
    px = _px(_rally([115.0] * 25))
    r = _label_at_event(px, MAIN)
    assert r["label_end"] == px["date"].iloc[11 + 20]


def test_holdout_is_masked_by_default():
    px = _px(_rally([115.0] * 25), start="2024-03-01")
    assert pd.isna(_label_at_event(px, MAIN)["y"])
    assert _label_at_event(px, MAIN, include_holdout=True)["y"] == 1


def test_purge_drops_training_rows_whose_label_crosses_the_cut():
    px = _px([100.0] * 600, start="2020-06-01")            # 每天都標;平盤 → 都是 neither_lower
    lab = make_labels(px, MAIN)
    for _, tr, va in walk_forward(lab, valid_years=(2021,)):
        assert lab.loc[tr, "label_end"].max() < pd.Timestamp("2021-01-01")
        assert lab.loc[va, "date"].min() >= pd.Timestamp("2021-01-01")
        assert lab.loc[va, "date"].max() < pd.Timestamp("2022-01-01")
        dropped = lab[(lab["date"] < pd.Timestamp("2021-01-01")) & ~tr]
        assert len(dropped) == 20                         # 最後 20 個交易日的標籤跨過切點


def test_final_split_requires_holdout_labels():
    px = _px([100.0] * 1200, start="2020-06-01")
    with pytest.raises(ValueError, match="include_holdout"):
        final_split(make_labels(px, MAIN))
    tr, te = final_split(make_labels(px, MAIN, include_holdout=True))
    assert te.any() and tr.any()


# ---------------------------------------------------------------- pandas 3
@pytest.fixture
def copy_on_write():
    """pandas 3 一律 copy-on-write:`to_numpy()` 拿到的是唯讀陣列。CI 裝的是 pandas 2,這裡打開它來模擬。"""
    if int(pd.__version__.split(".")[0]) >= 3:
        yield
    else:
        with pd.option_context("mode.copy_on_write", True):
            yield


def test_works_with_pandas3_copy_on_write(copy_on_write):
    assert len(find_events(_px(_rally([115.0] * 30)))) == 1
    lab = make_labels(_px([100.0] * 1200, start="2020-06-01"), MAIN, include_holdout=True)
    masks = [m for _, tr, va in walk_forward(lab) for m in (tr, va)] + list(final_split(lab))
    assert all(m.flags.writeable for m in masks)          # 拿到的 mask 可以直接改,例如 tr &= ...


@pytest.mark.parametrize("factor", [1.0, 0.998544, 0.9074033149171271,
                                    0.32868146675533627, 0.5722449967853727,     # 舊的比法會漏掉跌停
                                    0.4888506996347092, 0.9389289040944051])     # 舊的比法會漏掉漲停
def test_exact_ten_percent_moves_count_as_touching_whatever_the_adjustment(factor):
    """跌停剛好 −10%(620 → 558)、漲停剛好 +10%(620 → 682)都算碰到線 —— 還原因子是多少都一樣。
    (3563 2026-03-06:多一筆除息、因子變 0.998544,浮點誤差讓同一個跌停從「沒碰到」變「碰到」)"""
    rally = [500.0] * 6 + list(np.linspace(500.0, 650.0, 6)[1:])      # 第 t 天 650,第一根收跌 620 = 起點
    for nxt, outcome in ((558.0, "fell_first"), (682.0, "rose_first")):  # 620 × 0.9、620 × 1.1
        px = _px(np.asarray(rally + [620.0, nxt] + [600.0] * 25) * factor)
        ev = find_events(px).iloc[:1]                                  # 漲停那條之後會再形成一個事件,只看第一個
        lab = make_labels(px, MAIN, at=ev).iloc[0]
        assert lab["outcome"] == outcome and lab["hit_day"] == 1, (factor, nxt, lab.to_dict())


@pytest.mark.parametrize("factor", [1.0, 0.998544, 0.9074033149171271, 0.37])
def test_exact_fifteen_percent_rise_is_an_event_whatever_the_adjustment(factor):
    """5 天剛好漲 15.000%(100 → 115)也是事件(1449 2025-07-18 就是這種,換資料包後因子一變就消失或冒出來)。"""
    closes = np.asarray([100.0] * 6 + [103.0, 106.0, 109.0, 112.0, 115.0, 114.0] + [114.0] * 25) * factor
    assert len(find_events(_px(closes))) == 1
