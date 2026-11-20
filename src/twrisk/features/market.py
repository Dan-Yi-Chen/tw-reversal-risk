"""外部市場狀態 → 特徵:每天一組 9 個,同一天每檔股票都一樣(老師要我們試的外部資料)。

    from twdata import load_prices
    from twrisk.features import market_features

    px = load_prices(adjust=True)
    ext = market_features(px)            # code、date + 9 欄
    # 或者只要每天一列: market_by_date(px["date"].unique())

    # 跟凍結的 66 個比:python notebooks/danny/try_features.py twrisk.features:market_features

| 欄位 | 序列 | 算法 |
|---|---|---|
| `ext_vix` | VIX | 收盤(水準) |
| `ext_taiex_vol20` | 加權指數 | 近 20 個交易日對數報酬的標準差 |
| `ext_sp500_ret20`、`ext_sox_ret20`、`ext_kospi_ret20` | S&P 500、費城半導體、KOSPI | 近 20 個交易日的報酬 |
| `ext_gold_ret20`、`ext_wti_ret20`、`ext_usdtwd_chg20` | 黃金(GLD)、WTI、美元兌台幣 | 近 20 個交易日的報酬 |
| `ext_ust10y_chg20` | 美國 10 年期公債殖利率 | 近 20 個交易日的變化(百分點) |

**時間對齊(最重要)**:每個序列先在**它自己的交易日**上算,再用 `usable_from`(台股哪一天收盤後才能用)
往回找最新的一筆(as-of 合併)。美國的序列要隔一天才能用,所以台股 t 天拿到的是美國 t−1 晚上的收盤。
超過 10 天沒有新值(長假、資料源停更)就給空值。直接用 `date` 合併會用到預測當下還不知道的美股收盤。

跟 `technical_features` 分開放,是因為最終測試凍結的模型只用到原本的 66 個,不能被新特徵改到。
開發期的結果:加進主模型沒有幫助(`docs/MARKET_CHECK.md`)。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 欄名: (序列, 算法)
MARKET_SPECS = {
    "ext_vix": ("VIX", "level"),
    "ext_taiex_vol20": ("TAIEX", "vol20"),
    "ext_sp500_ret20": ("SP500", "ret20"),
    "ext_sox_ret20": ("SOX", "ret20"),
    "ext_kospi_ret20": ("KOSPI", "ret20"),
    "ext_gold_ret20": ("GOLD", "ret20"),
    "ext_wti_ret20": ("WTI", "ret20"),
    "ext_usdtwd_chg20": ("USDTWD", "ret20"),
    "ext_ust10y_chg20": ("UST10Y", "diff20"),
}
MARKET_FEATURES = list(MARKET_SPECS)
MAX_STALE_DAYS = 10


def series_value(close: pd.Series, how: str) -> pd.Series:
    """在序列自己的交易日上算:level / ret20 / diff20 / vol20(20 日對數報酬標準差)。"""
    v = pd.Series(close, dtype=float).reset_index(drop=True)
    if how == "level":
        return v
    if how == "ret20":
        return v / v.shift(20) - 1
    if how == "diff20":
        return v - v.shift(20)
    if how == "vol20":
        return np.log(v).diff().rolling(20, min_periods=20).std()
    raise ValueError(f"how 只能是 level / ret20 / diff20 / vol20,不是 {how!r}")


def asof_series(dates, market: pd.DataFrame, name: str, how: str, max_stale_days: int = MAX_STALE_DAYS) -> pd.Series:
    """一個序列對齊到台股日期:usable_from ≤ 日期的最新值;比日期早超過 max_stale_days 天就是空值。"""
    s = market[market["series"] == name].sort_values("date")
    if s.empty:
        raise KeyError(f"外部資料裡沒有 {name}(先用新版程式匯入資料包,`twdata.load_market()` 讀得到才行)")
    x = series_value(s["close"], how)
    r = pd.DataFrame({"usable_from": pd.to_datetime(s["usable_from"]).astype("datetime64[ns]").to_numpy(),
                      "x": x.to_numpy()}).dropna().sort_values("usable_from")
    left = pd.DataFrame({"date": pd.to_datetime(pd.Series(dates)).astype("datetime64[ns]")})
    order = np.argsort(left["date"].to_numpy(), kind="stable")
    j = pd.merge_asof(left.iloc[order], r, left_on="date", right_on="usable_from", direction="backward")
    val = j["x"].where((j["date"] - j["usable_from"]).dt.days <= max_stale_days).to_numpy()
    out = np.empty(len(left))
    out[order] = val
    return pd.Series(out, index=left.index)


def market_by_date(dates, market: pd.DataFrame | None = None, max_stale_days: int = MAX_STALE_DAYS) -> pd.DataFrame:
    """每個台股日期一列:date + 9 個外部特徵。dates 是台股的日期(事件的預測日 t+1)。"""
    if market is None:
        from twdata import load_market
        market = load_market()
    days = np.sort(pd.unique(pd.to_datetime(pd.Series(dates)).astype("datetime64[ns]")))
    out = pd.DataFrame({"date": days})
    for col, (name, how) in MARKET_SPECS.items():
        out[col] = asof_series(out["date"], market, name, how, max_stale_days).to_numpy()
    return out


def market_features(px: pd.DataFrame, market: pd.DataFrame | None = None,
                    max_stale_days: int = MAX_STALE_DAYS) -> pd.DataFrame:
    """給 try_features.py 用:px 的每個 (code, date) 一列,同一天每檔股票的值都一樣。"""
    by_date = market_by_date(px["date"].unique(), market, max_stale_days)
    keys = px[["code", "date"]].drop_duplicates().copy()
    by_date["date"] = by_date["date"].astype(keys["date"].dtype)
    return keys.merge(by_date, on="date", how="left", validate="many_to_one").reset_index(drop=True)
