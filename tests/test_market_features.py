"""外部市場特徵(twrisk.features.market):時間對齊不能偷看隔夜的美股、太久沒更新要給空值。不需要資料包。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from twrisk.features import MARKET_FEATURES, market_by_date, market_features
from twrisk.features.market import MARKET_SPECS

DAYS = pd.bdate_range("2026-01-05", periods=60)            # 台股、各市場都用同一組交易日(簡化)
US = {"SP500", "SOX", "VIX", "GOLD", "WTI", "USDTWD", "UST10Y"}   # 隔一天才能用的序列


def _market(overrides=None):
    """每個序列一條收盤線;美國的序列 usable_from = 下一個交易日。overrides: {序列: 收盤陣列}。"""
    rows = []
    rng = np.random.default_rng(0)
    for name in sorted({n for n, _ in MARKET_SPECS.values()}):     # 固定順序:測試資料不隨 hash seed 變
        close = (overrides or {}).get(name)
        if close is None:
            close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(DAYS))))
        usable = DAYS[1:].append(pd.DatetimeIndex([DAYS[-1] + pd.offsets.BDay(1)])) if name in US else DAYS
        rows.append(pd.DataFrame({"series": name, "date": DAYS, "close": close, "usable_from": usable}))
    return pd.concat(rows, ignore_index=True)


def test_us_series_use_previous_night_only():
    k = 40
    sp = np.where(np.arange(len(DAYS)) >= k, 200.0, 100.0)         # 第 k 天美股收盤跳到 200
    out = market_by_date(DAYS, _market({"SP500": sp})).set_index("date")["ext_sp500_ret20"]
    assert out.loc[DAYS[k]] == pytest.approx(0.0)                   # 台股第 k 天還看不到美國第 k 天的收盤
    assert out.loc[DAYS[k + 1]] == pytest.approx(1.0)               # 隔一天才看得到:200 / 100 − 1


def test_taiwan_series_usable_same_day_and_vol20():
    rng = np.random.default_rng(1)
    tw = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, len(DAYS))))
    out = market_by_date(DAYS, _market({"TAIEX": tw})).set_index("date")["ext_taiex_vol20"]
    want = pd.Series(np.log(tw)).diff().rolling(20, min_periods=20).std().to_numpy()
    np.testing.assert_allclose(out.to_numpy(), want, equal_nan=True)  # 台股當天收盤後就能用
    assert out.iloc[:20].isna().all() and out.iloc[20:].notna().all()


def test_stale_values_become_missing():
    m = _market()
    last = DAYS[30]
    m = m[~((m["series"] == "WTI") & (m["date"] > last))]           # WTI 在第 30 天之後停更
    out = market_by_date(DAYS, m).set_index("date")["ext_wti_ret20"]
    usable_last = DAYS[31]                                          # 美國序列隔一天才能用
    for d in DAYS[31:]:
        if (d - usable_last).days <= 10:
            assert out.loc[d] == pytest.approx(out.loc[usable_last])
        else:
            assert np.isnan(out.loc[d])


def test_market_features_one_row_per_code_date():
    px = pd.DataFrame({"code": np.repeat(["1101", "2330"], len(DAYS)), "date": np.tile(DAYS, 2)})
    out = market_features(px, _market())
    assert list(out.columns) == ["code", "date", *MARKET_FEATURES]
    assert len(out) == len(px) and not out.duplicated(["code", "date"]).any()
    a = out[out["code"] == "1101"].set_index("date")[MARKET_FEATURES]
    b = out[out["code"] == "2330"].set_index("date")[MARKET_FEATURES]
    pd.testing.assert_frame_equal(a, b)                             # 同一天每檔一樣


def test_unsorted_and_repeated_dates_go_back_to_their_rows():
    from twrisk.features.market import asof_series
    m = _market()
    want = asof_series(DAYS, m, "SP500", "ret20").to_numpy()
    rng = np.random.default_rng(2)
    pick = rng.integers(0, len(DAYS), 200)                          # 亂序、而且有重複
    got = asof_series(DAYS[pick], m, "SP500", "ret20").to_numpy()
    np.testing.assert_array_equal(got, want[pick])


def test_missing_series_is_a_clear_error():
    m = _market()
    with pytest.raises(KeyError, match="VIX"):
        market_by_date(DAYS, m[m["series"] != "VIX"])
