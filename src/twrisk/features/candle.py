"""K 線型態 → 特徵:陰陽線、前一根 K 棒、兩三根 K 棒組成的頭部型態(教科書的定義)。

    from twdata import load_prices
    from twrisk.labels import find_events, make_labels, MAIN
    from twrisk.features import candle_features

    px = load_prices(adjust=True)
    lab = make_labels(px, MAIN, at=find_events(px))
    data = lab.merge(candle_features(px), on=["code", "date"], how="left")

當天這一根的實體、上下影線、跳空已經在 `technical_features`(`k_body`、`k_upper`、`k_lower`、`gap_1`),這裡補:

- 前一根 K 棒。事件的 `date` 是第一根收跌那天(t+1),所以前一根就是高點那天(t)。
- 陰陽線:近 5、10 天有幾根紅 K,連續幾根黑 K、連續幾根紅 K。
- 頭部型態(1 = 出現、0 = 沒有):十字線、吊人線、流星線看前一根;空頭吞噬、烏雲罩頂、空頭母子看前一根 + 當天;
  夜星看三根。單根的型態要等下一根收低才算確認,而事件當天本來就收跌,所以看前一根。

跟 `technical_features` 分開放,是因為最終測試凍結的模型只用到原本的 `FEATURES`,不能被新特徵改到。

- 紅 K = 收盤 > 開盤、黑 K = 收盤 < 開盤(台股的顏色);收盤 = 開盤(十字線、一字線)兩邊都不算。
- 型態照 Nison (1991), *Japanese Candlestick Charting Techniques* 的定義;「長紅」「小實體」這種形容詞
  一律用固定門檻(占當根高低差的比例),寫在 `CANDLE_FEATURES` 的公式裡。
- 規矩跟 `technical_features` 一樣:只用到當天收盤為止、還原價、沒有價格的日子不算一天、回看不夠長的列是空值。

每個欄位的公式在 `CANDLE_FEATURES`,說明文件 `docs/FEATURES.md` 由它對照。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .technical import _k_bar, _prepare, _roll

# 欄位 → (指標, 公式)。順序就是輸出欄位的順序。實體、影線都是除以當根的高低差,紅 K 的實體為正、黑 K 為負。
CANDLE_FEATURES: dict[str, tuple[str, str]] = {
    "cdl_body_prev": ("前一根 K 棒", "前一天的實體 (close − open) / (high − low);一字線記 0"),
    "cdl_upper_prev": ("前一根 K 棒", "前一天的上影線 (high − max(open, close)) / (high − low)"),
    "cdl_lower_prev": ("前一根 K 棒", "前一天的下影線 (min(open, close) − low) / (high − low)"),
    "cdl_gap_prev": ("前一根 K 棒", "前一天的跳空:前一天開盤 / 前兩天收盤 − 1"),
    "cdl_red_5": ("陰陽線", "近 5 天(含今天)有幾根紅 K,0 ~ 5"),
    "cdl_red_10": ("陰陽線", "近 10 天(含今天)有幾根紅 K,0 ~ 10"),
    "cdl_black_streak": ("陰陽線", "到今天為止連續幾根黑 K;今天不是黑 K 記 0"),
    "cdl_red_streak_prev": ("陰陽線", "到前一天為止連續幾根紅 K;前一天不是紅 K 記 0"),
    "cdl_doji_prev": ("十字線", "前一天 |實體| ≤ 0.1(一字線不算)"),
    "cdl_hanging_man_prev": ("吊人線", "前一天下影線 ≥ 2 × |實體|、上影線 ≤ 0.1(一字線不算)"),
    "cdl_shooting_star_prev": ("流星線", "前一天上影線 ≥ 2 × |實體|、下影線 ≤ 0.1(一字線不算)"),
    "cdl_bear_engulfing": ("空頭吞噬", "前一天紅 K、今天黑 K;今天開盤 ≥ 前一天收盤、收盤 ≤ 前一天開盤,實體比前一天長"),
    "cdl_dark_cloud": ("烏雲罩頂", "前一天長紅(實體 ≥ 0.5)、今天黑 K;今天開盤 > 前一天最高,收盤低於前一天實體的一半、高於前一天開盤"),
    "cdl_bear_harami": ("空頭母子", "前一天長紅(實體 ≥ 0.5);今天的實體整個落在前一天的實體裡面,而且比較短"),
    "cdl_evening_star": ("夜星", "前兩天長紅(實體 ≥ 0.5);前一天小實體(|實體| ≤ 0.3)、整個在前兩天收盤之上;"
                                 "今天黑 K、收盤低於前兩天實體的一半"),
}


def _streak(g, flag: pd.Series) -> pd.Series:
    """到這一列為止連續幾列 flag = 1(這一列是 0 就記 0)。空值當成中斷,自己那一列是空值。"""
    f = flag.fillna(0.0)
    run = (f == 0).groupby(g, sort=False).cumsum()             # 每碰到一個 0 就換一段
    return f.groupby([g, run], sort=False).cumsum().where(flag.notna())


def candle_features(px: pd.DataFrame) -> pd.DataFrame:
    """`load_prices(adjust=True)` → 每個 (code, date) 一列,欄位見 `CANDLE_FEATURES`。"""
    d = _prepare(px)
    g = d["code"]
    o, h, low, c = (d[k] for k in ("adj_open", "adj_high", "adj_low", "adj_close"))
    out = pd.DataFrame({"code": d["code"], "date": d["date"]})

    def prev(x, k=1):
        return x.groupby(g, sort=False).shift(k)

    bars = _k_bar(o.to_numpy(), h.to_numpy(), low.to_numpy(), c.to_numpy())
    body, upper, lower = (pd.Series(p, index=d.index) for p in bars)
    rng = h - low
    o1, h1, c1, b1, u1, l1, r1 = prev(o), prev(h), prev(c), prev(body), prev(upper), prev(lower), prev(rng)
    o2, c2, b2 = prev(o, 2), prev(c, 2), prev(body, 2)
    out["cdl_body_prev"], out["cdl_upper_prev"], out["cdl_lower_prev"] = b1, u1, l1
    out["cdl_gap_prev"] = o1 / c2 - 1

    known = o.notna() & c.notna()
    red, black = (c > o).astype(float).where(known), (c < o).astype(float).where(known)
    out["cdl_red_5"], out["cdl_red_10"] = _roll(g, red, 5, "sum"), _roll(g, red, 10, "sum")
    out["cdl_black_streak"] = _streak(g, black)
    out["cdl_red_streak_prev"] = prev(_streak(g, red))

    def flag(cond, *inputs):
        """條件成立記 1、不成立記 0;用到的值有空值就是空值。"""
        ok = pd.concat(inputs, axis=1).notna().all(axis=1)
        return cond.astype(float).where(ok)

    with np.errstate(invalid="ignore"):
        long_red1 = (c1 > o1) & (b1 >= 0.5)
        out["cdl_doji_prev"] = flag((r1 > 0) & (b1.abs() <= 0.1), b1)
        out["cdl_hanging_man_prev"] = flag((r1 > 0) & (l1 >= 2 * b1.abs()) & (u1 <= 0.1), b1, u1, l1)
        out["cdl_shooting_star_prev"] = flag((r1 > 0) & (u1 >= 2 * b1.abs()) & (l1 <= 0.1), b1, u1, l1)
        out["cdl_bear_engulfing"] = flag((c1 > o1) & (c < o) & (o >= c1) & (c <= o1) & (o - c > c1 - o1),
                                         o, c, o1, c1)
        out["cdl_dark_cloud"] = flag(long_red1 & (c < o) & (o > h1) & (c < (o1 + c1) / 2) & (c > o1),
                                     o, c, o1, h1, c1, b1)
        out["cdl_bear_harami"] = flag(long_red1 & (np.maximum(o, c) <= c1) & (np.minimum(o, c) >= o1)
                                      & ((c - o).abs() < c1 - o1), o, c, o1, c1, b1)
        out["cdl_evening_star"] = flag((c2 > o2) & (b2 >= 0.5) & (b1.abs() <= 0.3) & (np.minimum(o1, c1) > c2)
                                       & (c < o) & (c < (o2 + c2) / 2), o, c, o1, c1, b1, o2, c2, b2)
    return out[["code", "date", *CANDLE_FEATURES]]
