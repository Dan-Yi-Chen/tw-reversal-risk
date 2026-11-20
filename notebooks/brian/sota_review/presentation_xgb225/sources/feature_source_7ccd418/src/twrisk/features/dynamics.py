"""特徵的「方向」和「加速度」、市場寬度 → 225 個候選(凍結的 66 個 + 新的 159 個)。

    from twdata import load_prices
    from twrisk.features import dynamics_features

    px = load_prices(adjust=True, with_margin=True)
    new = dynamics_features(px)          # code、date + 159 欄;預設只算急漲事件那幾天(要每一天:at=px)

    # 跟凍結的 66 個比(只用開發期):python notebooks/danny/try_features.py twrisk.features:dynamics_features
    # 完整的檢查(三級判準、2017–2018 往回測):python notebooks/danny/dynamics_check.py

| 組 | 幾個 | 欄名 | 算法 |
|---|---|---|---|
| 個股的方向 | 66 | `<特徵>_d5` | 凍結的 66 個特徵,今天 − 5 天前(那檔股票自己的交易日) |
| 個股的加速度 | 66 | `<特徵>_a5` | (今天 − 5 天前) − (5 天前 − 10 天前);前面不到 10 天就是空值 |
| 大盤的水準 | 9 | `mkt_*` | 見下表,每天一個值,同一天每檔股票都一樣 |
| 大盤的方向、加速度 | 18 | `mkt_*_d5`、`mkt_*_a5` | 同上,在市場交易日上算 |

| 大盤欄位 | 意思 |
|---|---|
| `mkt_taiex_ret5` | 加權指數近 5 個交易日漲跌 |
| `mkt_taiex_gap20` | 加權指數距 20 日均線(收盤 ÷ 均線 − 1) |
| `mkt_adl_chg20` | 騰落線近 20 天變化:20 天(上漲家數 − 下跌家數)的和 ÷ 20 天有報酬的家數和 |
| `mkt_adl_gap20` | 騰落線距 20 日均線 ÷ 當天家數 |
| `mkt_adr10` | 10 日漲跌比(ADR):10 天上漲家數和 ÷ 10 天下跌家數和 |
| `mkt_above_ma20` | 收盤站上自己 20 日均線的股票比例 |
| `mkt_nh_nl60` | 收盤是 60 日新高的比例 − 60 日新低的比例 |
| `mkt_dec_ratio5` | 近 5 天下跌家數比例的平均 |
| `mkt_dec_amt5` | 近 5 天下跌股票的成交金額 ÷ 全部成交金額 |

- 市場寬度用資料包裡的全部普通股(還原收盤、成交金額)現算;加權指數用資料包的外部市場資料(台股收盤後當天就能用)。
- 跟 `technical_features` 分開放:最終測試凍結的模型只用原本的 66 個,不能被新特徵改到。
- 開發期「可能有幫助」(區間含 0);用 2017–2018 往回測沒有重現 → 不進主模型(`docs/DYNAMICS_CHECK.md`)。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .margin import MARGIN_FEATURES, margin_features
from .technical import FEATURES, technical_features

K = 5                                    # 方向 = 今天 − K 天前;加速度 = 方向 − K 天前的方向

# 跟別的特徵高度相關、最終測試拿掉的 15 個(同 notebooks/danny/margin_and_mars.py,測試會檢查兩邊一樣)
REDUNDANT = ["cci_20", "kd_k", "high_gap_60", "ma_gap_20", "w_ma_gap_5", "w_ret_4", "ma_gap_60", "macd", "macd_signal",
             "w_ret_13", "w_ma_gap_10", "w_ma_gap_20", "w_cci_20", "w_rsi_14", "w_kd_d"]
FROZEN_TECH = [c for c in FEATURES if c not in REDUNDANT]          # 技術指標 56 個
FROZEN_66 = FROZEN_TECH + list(MARGIN_FEATURES)                     # 最終測試凍結的 66 個

STOCK_DYNAMICS = [f"{c}_d{K}" for c in FROZEN_66] + [f"{c}_a{K}" for c in FROZEN_66]
BREADTH_LEVEL = ["mkt_taiex_ret5", "mkt_taiex_gap20", "mkt_adl_chg20", "mkt_adl_gap20", "mkt_adr10",
                 "mkt_above_ma20", "mkt_nh_nl60", "mkt_dec_ratio5", "mkt_dec_amt5"]
BREADTH_FEATURES = BREADTH_LEVEL + [f"{c}_{s}{K}" for c in BREADTH_LEVEL for s in ("d", "a")]
DYNAMICS_FEATURES = STOCK_DYNAMICS + BREADTH_FEATURES               # 新的 159 個
KEYS = ["code", "date"]


def _at(px: pd.DataFrame, at) -> pd.DataFrame:
    """要算哪些 (code, date):預設 = 急漲事件(預測日 t+1)。"""
    if at is None:
        from twrisk.labels import find_events
        at = find_events(px)
    out = at[KEYS].reset_index(drop=True)
    if out.duplicated(KEYS).any():
        raise ValueError("at 裡有重複的 (code, date)")
    return out


# ---------------------------------------------------------------- 個股
def stock_dynamics(px: pd.DataFrame, at=None, *, tech: pd.DataFrame | None = None,
                   margin: pd.DataFrame | None = None, k: int = K) -> pd.DataFrame:
    """凍結的 66 個特徵各自的方向 `_d{k}` 和加速度 `_a{k}`,在那檔股票自己的交易日上算。

    回傳 at 的每個 (code, date) 一列:code、date + 132 欄。tech / margin = 已經算好的
    technical_features(px)、margin_features(px)(可省略,省略就現算)。
    """
    at = _at(px, at)
    tech = technical_features(px) if tech is None else tech
    margin = margin_features(px) if margin is None else margin
    tcols, mcols = list(FROZEN_TECH), list(MARGIN_FEATURES)
    if tech.duplicated(KEYS).any() or margin.duplicated(KEYS).any():
        raise ValueError("technical_features / margin_features 有重複的 (code, date)")

    # 那檔股票自己的第幾個交易日(technical_features 的列 = 有還原收盤的日子)
    srt = (tech[KEYS].reset_index(drop=True).assign(_r=np.arange(len(tech)))
           .sort_values(KEYS).reset_index(drop=True))
    pos = srt.groupby("code", sort=False).cumcount().to_numpy()
    s = at.merge(srt[KEYS].reset_index().rename(columns={"index": "_s"}), on=KEYS, how="left")["_s"]
    if s.isna().any():
        raise KeyError(f"有 {int(s.isna().sum())} 個 (code, date) 不在 technical_features(px) 裡")
    s = s.to_numpy(int)

    def values(offset: int) -> np.ndarray:
        """往前 offset 個交易日那一列的 66 個特徵(超出開頭的先拿第 0 列,之後會被遮掉)。"""
        rows = srt["_r"].to_numpy()[np.maximum(s - offset, 0)]
        t = tech[tcols].iloc[rows].to_numpy(np.float64)
        keys = tech[KEYS].iloc[rows].reset_index(drop=True)
        m = keys.merge(margin[KEYS + mcols], on=KEYS, how="left", validate="many_to_one")[mcols].to_numpy(np.float64)
        return np.hstack([t, m])

    x0, x5, x10 = values(0), values(k), values(2 * k)
    ok = (pos[s] >= 2 * k)[:, None]
    d = np.where(ok, x0 - x5, np.nan)
    a = np.where(ok, (x0 - x5) - (x5 - x10), np.nan)
    cols = [f"{c}_d{k}" for c in FROZEN_66] + [f"{c}_a{k}" for c in FROZEN_66]
    return pd.concat([at, pd.DataFrame(np.hstack([d, a]), columns=cols)], axis=1)


# ---------------------------------------------------------------- 大盤(市場寬度)
def _taiex(market: pd.DataFrame | None) -> pd.Series:
    if market is None:
        from twdata import load_market
        market = load_market()
    m = market[market["series"] == "TAIEX"].sort_values("date")
    if m.empty:
        raise KeyError("外部資料裡沒有 TAIEX(先匯入十年資料包,`twdata.load_market()` 讀得到才行)")
    if "usable_from" in m.columns and not (pd.to_datetime(m["usable_from"]) == pd.to_datetime(m["date"])).all():
        raise ValueError("TAIEX 的 usable_from 跟 date 不一樣:這裡假設台股收盤後當天就能用,要先確認資料")
    tx = m.set_index("date")["close"].astype(float)
    tx.index = pd.to_datetime(tx.index).astype("datetime64[ns]")
    return tx


def breadth_by_date(px: pd.DataFrame, market: pd.DataFrame | None = None, k: int = K) -> pd.DataFrame:
    """每個交易日一列:index = 日期,27 欄(9 個大盤指標的水準、方向、加速度)。

    家數、比例都用那天有還原收盤的普通股算;報酬 = 還原收盤的日報酬。全部只往回看。
    """
    d = (px.loc[px["adj_close"].notna(), ["code", "date", "adj_close", "turnover_twd"]]
         .sort_values(KEYS).reset_index(drop=True))
    g = d.groupby("code", sort=False)["adj_close"]
    d["r"] = g.pct_change()
    d["amt"] = d["turnover_twd"].astype(float)
    d["above20"] = d["adj_close"] > g.transform(lambda x: x.rolling(20, min_periods=20).mean())
    d["has20"] = g.transform(lambda x: x.rolling(20, min_periods=20).count()).ge(20)
    d["nh60"] = d["adj_close"] >= g.transform(lambda x: x.rolling(60, min_periods=60).max())
    d["nl60"] = d["adj_close"] <= g.transform(lambda x: x.rolling(60, min_periods=60).min())
    d["has60"] = g.transform(lambda x: x.rolling(60, min_periods=60).count()).ge(60)
    okr = d["r"].notna()
    h60 = d[d["has60"]]
    day = pd.DataFrame({
        "adv": d[okr & (d["r"] > 0)].groupby("date").size(),
        "dec": d[okr & (d["r"] < 0)].groupby("date").size(),
        "n": d[okr].groupby("date").size(),
        "amt_all": d[okr].groupby("date")["amt"].sum(),
        "amt_down": d[okr & (d["r"] < 0)].groupby("date")["amt"].sum(),
        "above": d[d["has20"]].groupby("date")["above20"].mean(),
        "nhnl": h60.groupby("date")["nh60"].mean() - h60.groupby("date")["nl60"].mean(),
    }).sort_index().fillna({"adv": 0, "dec": 0, "amt_down": 0})
    adl = (day["adv"] - day["dec"]).cumsum()
    mkt = pd.DataFrame(index=day.index)
    mkt["mkt_adl_chg20"] = ((day["adv"] - day["dec"]).rolling(20, min_periods=20).sum()
                            / day["n"].rolling(20, min_periods=20).sum())
    mkt["mkt_adl_gap20"] = (adl - adl.rolling(20, min_periods=20).mean()) / day["n"]
    mkt["mkt_adr10"] = day["adv"].rolling(10, min_periods=10).sum() / day["dec"].rolling(10, min_periods=10).sum()
    mkt["mkt_above_ma20"] = day["above"]
    mkt["mkt_nh_nl60"] = day["nhnl"]
    mkt["mkt_dec_ratio5"] = (day["dec"] / day["n"]).rolling(5, min_periods=5).mean()
    mkt["mkt_dec_amt5"] = day["amt_down"].rolling(5, min_periods=5).sum() / day["amt_all"].rolling(5, min_periods=5).sum()
    tx = _taiex(market)
    mkt.index = pd.to_datetime(mkt.index).astype("datetime64[ns]")
    mkt.insert(0, "mkt_taiex_gap20", (tx / tx.rolling(20, min_periods=20).mean() - 1).reindex(mkt.index))
    mkt.insert(0, "mkt_taiex_ret5", (tx / tx.shift(5) - 1).reindex(mkt.index))
    assert list(mkt.columns) == BREADTH_LEVEL
    for c in BREADTH_LEVEL:                       # 市場交易日:今天 − k 天前;(今天 − k 天前) − (k 天前 − 2k 天前)
        mkt[f"{c}_d{k}"] = mkt[c] - mkt[c].shift(k)
        mkt[f"{c}_a{k}"] = mkt[f"{c}_d{k}"] - mkt[f"{c}_d{k}"].shift(k)
    mkt.index.name = "date"
    return mkt


def breadth_features(px: pd.DataFrame, at=None, market: pd.DataFrame | None = None, k: int = K) -> pd.DataFrame:
    """at 的每個 (code, date) 一列:code、date + 27 個大盤欄位(同一天每檔股票都一樣)。"""
    at = _at(px, at)
    mkt = breadth_by_date(px, market, k)
    left = at.assign(_d=pd.to_datetime(at["date"]).astype("datetime64[ns]"))
    out = left.merge(mkt, left_on="_d", right_index=True, how="left", validate="many_to_one")
    return out.drop(columns="_d").reset_index(drop=True)


def dynamics_features(px: pd.DataFrame, at=None, market: pd.DataFrame | None = None, *,
                      tech: pd.DataFrame | None = None, margin: pd.DataFrame | None = None) -> pd.DataFrame:
    """新的 159 個 = 個股方向／加速度 132 個 + 大盤 27 個。at 的每個 (code, date) 一列(預設 = 急漲事件)。

    給 try_features.py 用:`python notebooks/danny/try_features.py twrisk.features:dynamics_features`
    """
    at = _at(px, at)
    s = stock_dynamics(px, at, tech=tech, margin=margin)
    b = breadth_features(px, at, market)
    out = s.merge(b, on=KEYS, how="left", validate="one_to_one")
    assert list(out.columns) == KEYS + DYNAMICS_FEATURES
    return out
