"""SOTA 論文用到、我們原本沒有的教科書指標 → 特徵。

    from twdata import load_prices
    from twrisk.labels import find_events, make_labels, MAIN
    from twrisk.features import paper_features

    px = load_prices(adjust=True)
    lab = make_labels(px, MAIN, at=find_events(px))
    data = lab.merge(paper_features(px), on=["code", "date"], how="left")

出處:Kang (2025), arXiv:2504.02249 第 III 節列的技術指標裡,`technical_features` 還沒有的幾個:
一目均衡表、Stochastic RSI、CMF(Chaikin 資金流量)、120 / 240 天 EMA。
跟 `technical_features` 分開放,是因為最終測試凍結的模型只用到原本的 `FEATURES`,不能被新指標改到。

- 規矩跟 `technical_features` 一樣:只用到當天收盤為止、還原價、量能用成交金額、沒有價格的日子不算一天、
  回看不夠長的列是空值。
- 一目均衡表的先行帶是「畫在 26 天後」的線:今天看到的雲,是 26 天前算出來的值,所以沒有用到未來。
- 240 天 EMA 要 240 天才有值;資料從 2016-01-04 開始,2016 年的事件這一欄大多是空值。

每個欄位的公式在 `PAPER_FEATURES`,說明文件 `docs/FEATURES.md` 由它對照。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .technical import _ewm, _prepare, _roll, _rsi

# 欄位 → (指標, 公式)。順序就是輸出欄位的順序。
PAPER_FEATURES: dict[str, tuple[str, str]] = {
    "ichi_conv_gap": ("一目均衡表", "close / 轉換線 − 1;轉換線 = (9 天最高 + 9 天最低) / 2"),
    "ichi_base_gap": ("一目均衡表", "close / 基準線 − 1;基準線 = (26 天最高 + 26 天最低) / 2"),
    "ichi_span_a_gap": ("一目均衡表", "close / 先行帶 A − 1;先行帶 A = (轉換線 + 基準線) / 2,用 26 天前算的值"),
    "ichi_span_b_gap": ("一目均衡表", "close / 先行帶 B − 1;先行帶 B = (52 天最高 + 52 天最低) / 2,用 26 天前算的值"),
    "stoch_rsi_k": ("Stochastic RSI", "StochRSI = (rsi_14 − 14 天最低 rsi_14) / (14 天最高 − 最低) × 100;K = 它的 3 天平均"),
    "stoch_rsi_d": ("Stochastic RSI", "D = K 的 3 天平均"),
    "cmf_20": ("CMF 資金流量", "20 天 Σ(位置 × 成交金額) / Σ 成交金額;位置 = ((close − low) − (high − close)) / (high − low),一字線記 0"),
    "ema_gap_120": ("EMA 乖離", "close / EMA120 − 1"),
    "ema_gap_240": ("EMA 乖離", "close / EMA240 − 1"),
}

SPAN_SHIFT = 26                                                 # 先行帶畫在 26 天後


def paper_features(px: pd.DataFrame) -> pd.DataFrame:
    """`load_prices(adjust=True)` → 每個 (code, date) 一列,欄位見 `PAPER_FEATURES`。"""
    d = _prepare(px)
    g = d["code"]
    h, low, c, amt = (d[k] for k in ("adj_high", "adj_low", "adj_close", "turnover_twd"))
    out = pd.DataFrame({"code": d["code"], "date": d["date"]})

    def mid(n):
        return (_roll(g, h, n, "max") + _roll(g, low, n, "min")) / 2

    conv, base = mid(9), mid(26)
    span_a = ((conv + base) / 2).groupby(g, sort=False).shift(SPAN_SHIFT)
    span_b = mid(52).groupby(g, sort=False).shift(SPAN_SHIFT)
    for col, line in (("ichi_conv_gap", conv), ("ichi_base_gap", base), ("ichi_span_a_gap", span_a),
                      ("ichi_span_b_gap", span_b)):
        out[col] = c / line - 1

    # Stochastic RSI(14, 14, 3, 3):RSI 在近 14 天裡的相對位置;14 天 RSI 都一樣(沒有高低差)是空值
    rsi = pd.Series(_rsi(g, c, c.groupby(g, sort=False).shift(1)), index=d.index)
    r_hi, r_lo = _roll(g, rsi, 14, "max"), _roll(g, rsi, 14, "min")
    with np.errstate(divide="ignore", invalid="ignore"):
        stoch = pd.Series(np.where(r_hi > r_lo, (rsi - r_lo) / (r_hi - r_lo) * 100, np.nan), index=d.index)
    k_line = _roll(g, stoch, 3, "mean")
    out["stoch_rsi_k"] = k_line
    out["stoch_rsi_d"] = _roll(g, k_line, 3, "mean")

    # CMF(20 天):收盤落在當天高低區間的哪裡(−1 ~ 1),用成交金額加權
    rng = h - low
    with np.errstate(divide="ignore", invalid="ignore"):
        place = pd.Series(np.where(rng > 0, ((c - low) - (h - c)) / rng, np.where(rng.notna(), 0.0, np.nan)),
                          index=d.index)
    flow, total = _roll(g, place * amt, 20, "sum"), _roll(g, amt, 20, "sum")
    with np.errstate(divide="ignore", invalid="ignore"):
        out["cmf_20"] = np.where(total > 0, flow / total, np.nan)

    for n in (120, 240):
        out[f"ema_gap_{n}"] = c / _ewm(g, c, 2 / (n + 1), n) - 1
    return out[["code", "date", *PAPER_FEATURES]]
