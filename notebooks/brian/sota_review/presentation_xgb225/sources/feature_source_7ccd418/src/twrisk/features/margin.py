"""融資融券 → 特徵。

    from twdata import load_prices
    from twrisk.labels import find_events, make_labels, MAIN
    from twrisk.features import margin_features

    px = load_prices(adjust=True, with_margin=True)
    lab = make_labels(px, MAIN, at=find_events(px))
    data = lab.merge(margin_features(px), on=["code", "date"], how="left")

- **時間點**:融資融券是當天**盤後**才公布。事件在第一根下跌那天(t+1)收盤、當天資料都公布之後才預測,
  標籤從 t+2 才開始算,所以 t+1 當天的融資融券可以用。不要拿同一天的融資去解釋同一天的報酬。
- **只用同一天自己比自己的比例**(使用率、券資比、占成交量的比重):股票分割、減資會讓張數一次跳一階,
  直接比較不同天的餘額張數會出現假的變化;比例不會。
- 不能融資的股票(融資限額是 0,例如剛上市、全額交割)使用率是空值,`m_eligible` 記 0。
- 沒有價格的日子(只有零股成交)不算一天,跟標籤、技術指標一樣。

每個欄位的公式在 `MARGIN_FEATURES`,說明文件 `docs/FEATURES.md` 由它對照。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 欄位 → (指標, 公式)。順序就是輸出欄位的順序。
MARGIN_FEATURES: dict[str, tuple[str, str]] = {
    "m_eligible": ("融資", "可以融資(融資限額 > 0)記 1,不行記 0"),
    "m_util": ("融資", "融資使用率 = 融資餘額 / 融資限額 × 100"),
    "m_util_chg_5": ("融資", "融資使用率 − 5 天前的融資使用率(百分點)"),
    "m_util_chg_20": ("融資", "融資使用率 − 20 天前的融資使用率(百分點)"),
    "m_buy_ratio": ("融資", "當天融資買進 / 當天成交量"),
    "m_net_buy_5": ("融資", "近 5 天 (融資買進 − 融資賣出) / 近 5 天成交量"),
    "m_net_buy_20": ("融資", "近 20 天 (融資買進 − 融資賣出) / 近 20 天成交量"),
    "s_ratio": ("融券", "券資比 = 融券餘額 / 融資餘額 × 100"),
    "s_ratio_chg_5": ("融券", "券資比 − 5 天前的券資比(百分點)"),
    "s_net_sell_5": ("融券", "近 5 天 (融券賣出 − 融券買進) / 近 5 天成交量"),
}

_COLS = ["code", "date", "adj_close", "volume_shares", "margin_balance", "margin_limit", "margin_buy",
         "margin_sell", "short_balance", "short_buy", "short_sell"]
LOT = 1000                                                      # 融資融券的單位是張,成交量的單位是股


def _ratio(a, b, scale=1.0):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, scale * a / b, np.nan)


def margin_features(px: pd.DataFrame) -> pd.DataFrame:
    """`load_prices(adjust=True, with_margin=True)` → 每個 (code, date) 一列的融資融券特徵,欄位見 `MARGIN_FEATURES`。"""
    missing = [c for c in _COLS if c not in px.columns]
    if missing:
        raise KeyError(f"缺少欄位 {missing}。請用 `load_prices(adjust=True, with_margin=True)` 的輸出")
    d = px.loc[px["adj_close"].notna(), _COLS].sort_values(["code", "date"]).reset_index(drop=True)
    g = d["code"]
    vol = d["volume_shares"].astype("float64")
    out = pd.DataFrame({"code": d["code"], "date": d["date"]})

    def before(values, k):
        return pd.Series(np.asarray(values, dtype=float), index=d.index).groupby(g, sort=False).shift(k)

    def window_sum(values, n):
        s = pd.Series(np.asarray(values, dtype=float), index=d.index)
        return s.groupby(g, sort=False).transform(lambda x: x.rolling(n, min_periods=n).sum())

    limit = d["margin_limit"]
    out["m_eligible"] = np.where(limit.isna(), np.nan, (limit > 0).astype(float))
    util = _ratio(d["margin_balance"], limit, 100)
    out["m_util"] = util
    for k in (5, 20):
        out[f"m_util_chg_{k}"] = util - before(util, k)
    out["m_buy_ratio"] = _ratio(d["margin_buy"] * LOT, vol)
    net_buy = (d["margin_buy"] - d["margin_sell"]) * LOT
    for k in (5, 20):
        out[f"m_net_buy_{k}"] = _ratio(window_sum(net_buy, k), window_sum(vol, k))
    s_ratio = _ratio(d["short_balance"], d["margin_balance"], 100)
    out["s_ratio"] = s_ratio
    out["s_ratio_chg_5"] = s_ratio - before(s_ratio, 5)
    out["s_net_sell_5"] = _ratio(window_sum((d["short_sell"] - d["short_buy"]) * LOT, 5), window_sum(vol, 5))
    return out[["code", "date", *MARGIN_FEATURES]]
