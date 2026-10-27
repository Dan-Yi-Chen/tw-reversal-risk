"""常見的技術分析指標 → 特徵。

    from twdata import load_prices
    from twrisk.labels import find_events, make_labels, MAIN
    from twrisk.features import technical_features

    px = load_prices(adjust=True)
    lab = make_labels(px, MAIN, at=find_events(px))
    data = lab.merge(technical_features(px), on=["code", "date"], how="left")

每一列 = 一檔股票的一天,只用到**那一天收盤為止**的資料。事件的 `date` 是做預測的那一天
(第一根下跌那天收盤後),所以直接用 (code, date) 合併就不會用到未來。

- 價格一律用還原價(`adj_*`):除權息、減資、股票分割都已處理。
- 量能用**成交金額**(`turnover_twd`),不用股數 —— 面額變更(股票分割)會讓股數一次變 10 倍,金額不會。
- 沒有價格的日子(只有零股成交)不算一天,跟標籤的算法一樣。
- 回看期間不夠長的列(例如剛上市的股票)是空值,不補值。要不要補、怎麼補,由用的人決定。

每個欄位的公式在 `FEATURES`,說明文件 `docs/FEATURES.md` 由它對照。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 欄位 → (指標, 公式)。順序就是輸出欄位的順序。
FEATURES: dict[str, tuple[str, str]] = {
    "ret_1": ("報酬率", "close / close[1 天前] − 1"),
    "ret_5": ("報酬率", "close / close[5 天前] − 1"),
    "ret_10": ("報酬率", "close / close[10 天前] − 1"),
    "ret_20": ("報酬率", "close / close[20 天前] − 1"),
    "ma_gap_5": ("均線乖離", "close / MA5 − 1"),
    "ma_gap_20": ("均線乖離", "close / MA20 − 1"),
    "ma_gap_60": ("均線乖離", "close / MA60 − 1"),
    "rsi_14": ("RSI", "Wilder 平滑:100 − 100 / (1 + 平均漲幅 / 平均跌幅),14 天"),
    "macd": ("MACD", "(EMA12 − EMA26) / close"),
    "macd_signal": ("MACD", "MACD 的 EMA9(同樣除以 close)"),
    "macd_hist": ("MACD", "macd − macd_signal"),
    "kd_k": ("KD", "RSV9 = (close − 9 天最低) / (9 天最高 − 9 天最低) × 100;K = 2/3 × 前一天 K + 1/3 × RSV"),
    "kd_d": ("KD", "D = 2/3 × 前一天 D + 1/3 × K"),
    "williams_r_14": ("威廉指標", "(14 天最高 − close) / (14 天最高 − 14 天最低) × (−100)"),
    "bb_pct_b": ("布林通道", "(close − 下軌) / (上軌 − 下軌),20 天、2 倍標準差"),
    "bb_width": ("布林通道", "(上軌 − 下軌) / 中軌"),
    "atr_14": ("ATR", "真實區間的 Wilder 平均(14 天)/ close"),
    "volatility_20": ("歷史波動度", "近 20 天日對數報酬的標準差"),
    "cci_20": ("CCI", "(典型價 − 20 天平均) / (0.015 × 20 天平均絕對偏差),典型價 = (high + low + close) / 3"),
    "turnover_ratio_5": ("量比", "成交金額 / 前 5 天平均成交金額"),
    "turnover_ratio_20": ("量比", "成交金額 / 前 20 天平均成交金額"),
    "high_gap_60": ("離前高", "close / 60 天最高價 − 1"),
    # 背離:比較兩個高點 —— 最近 5 天收盤最高的那天,和再往前 20 天(6~25 天前)收盤最高的那天
    "price_hh_20": ("背離", "最近高點的收盤 / 前一個高點的收盤 − 1;> 0 表示價格創新高"),
    "div_rsi_20": ("背離", "rsi_14 在最近高點那天 − 在前一個高點那天;價格創高而這個 < 0 = RSI 頂背離"),
    "div_macd_20": ("背離", "macd 在最近高點那天 − 在前一個高點那天;價格創高而這個 < 0 = MACD 頂背離"),
    "div_kd_20": ("背離", "kd_k 在最近高點那天 − 在前一個高點那天;價格創高而這個 < 0 = KD 頂背離"),
    "div_turnover_20": ("背離(價量)", "log(最近 5 天平均成交金額 / 前 20 天平均成交金額);價格創高而這個 < 0 = 價漲量縮"),
    "bear_div_count": ("背離", "價格創高時,RSI、MACD、K、成交金額有幾個沒跟著變高(0~4);價格沒創高記 0"),
}

_COLS = ["code", "date", "adj_open", "adj_high", "adj_low", "adj_close", "turnover_twd"]


def _prepare(px: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in _COLS if c not in px.columns]
    if missing:
        raise KeyError(f"缺少欄位 {missing}。請用 `load_prices(adjust=True)` 的輸出,不要用未還原價")
    d = px.loc[px["adj_close"].notna(), _COLS].sort_values(["code", "date"]).reset_index(drop=True)
    d["turnover_twd"] = d["turnover_twd"].astype("float64")
    return d


def _ewm(g, col_values: pd.Series, alpha: float, min_periods: int) -> pd.Series:
    """每檔股票各自的指數平均(adjust=False,遞迴式)。"""
    return col_values.groupby(g, sort=False).transform(
        lambda s: s.ewm(alpha=alpha, adjust=False, min_periods=min_periods).mean())


def _roll(g, values: pd.Series, n: int, how: str, **kw) -> pd.Series:
    """每檔股票各自的滾動視窗,視窗不滿 n 天就是空值。"""
    return values.groupby(g, sort=False).transform(lambda s: getattr(s.rolling(n, min_periods=n), how)(**kw))


def _mean_abs_dev(values: np.ndarray, n: int) -> np.ndarray:
    """滾動平均絕對偏差(CCI 用)。前 n−1 列是空值。"""
    out = np.full(len(values), np.nan)
    if len(values) >= n:
        w = np.lib.stride_tricks.sliding_window_view(values, n)
        out[n - 1:] = np.abs(w - w.mean(axis=1, keepdims=True)).mean(axis=1)
    return out


def _two_peaks(c: np.ndarray, pos: np.ndarray, recent: int = 5, prior: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """每一列:最近 `recent` 天收盤最高那天的列號,和再往前 `prior` 天收盤最高那天的列號(同價取較早那天)。
    回看不夠(或會跨到上一檔股票)的列是 −1。"""
    n, span = len(c), recent + prior
    a, b = np.full(n, -1), np.full(n, -1)
    if n >= span:
        w = np.lib.stride_tricks.sliding_window_view(c, span)       # 第 j 列 = c[j .. j+span−1],結尾是 i = j+span−1
        i = np.arange(span - 1, n)
        ok = pos[i] >= span - 1
        a[i[ok]] = (w[:, prior:].argmax(axis=1) + i - recent + 1)[ok]
        b[i[ok]] = (w[:, :prior].argmax(axis=1) + i - span + 1)[ok]
    return a, b


def technical_features(px: pd.DataFrame) -> pd.DataFrame:
    """`load_prices(adjust=True)` → 每個 (code, date) 一列的技術指標,欄位見 `FEATURES`。"""
    d = _prepare(px)
    g = d["code"]
    o, h, low, c, amt = (d[k] for k in ("adj_open", "adj_high", "adj_low", "adj_close", "turnover_twd"))
    prev_c = c.groupby(g, sort=False).shift(1)
    out = pd.DataFrame({"code": d["code"], "date": d["date"]})

    for k in (1, 5, 10, 20):
        out[f"ret_{k}"] = c / c.groupby(g, sort=False).shift(k) - 1
    for n in (5, 20, 60):
        out[f"ma_gap_{n}"] = c / _roll(g, c, n, "mean") - 1

    # RSI(Wilder):平均漲幅 / 平均跌幅;都沒跌是 100,都沒動(一字線)是 50
    delta = c - prev_c
    up = _ewm(g, delta.clip(lower=0), 1 / 14, 14)
    down = _ewm(g, (-delta).clip(lower=0), 1 / 14, 14)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["rsi_14"] = np.where(down > 0, 100 - 100 / (1 + up / down),
                                 np.where(up > 0, 100.0, np.where(up.notna(), 50.0, np.nan)))

    # MACD(12, 26, 9),除以收盤價讓高價股、低價股可以比
    ema12 = _ewm(g, c, 2 / 13, 12)
    ema26 = _ewm(g, c, 2 / 27, 26)
    macd = ema12 - ema26
    signal = _ewm(g, macd, 2 / 10, 9)
    out["macd"] = macd / c
    out["macd_signal"] = signal / c
    out["macd_hist"] = (macd - signal) / c

    # KD(台股常用的 9, 3, 3)。9 天沒有高低差(一字線)時 RSV 記 50
    hi9, lo9 = _roll(g, h, 9, "max"), _roll(g, low, 9, "min")
    with np.errstate(divide="ignore", invalid="ignore"):
        rsv = pd.Series(np.where(hi9 > lo9, (c - lo9) / (hi9 - lo9) * 100, np.where(hi9.notna(), 50.0, np.nan)),
                        index=d.index)
    k_line = _ewm(g, rsv, 1 / 3, 1)
    out["kd_k"] = k_line
    out["kd_d"] = _ewm(g, k_line, 1 / 3, 1)

    hi14, lo14 = _roll(g, h, 14, "max"), _roll(g, low, 14, "min")
    with np.errstate(divide="ignore", invalid="ignore"):
        out["williams_r_14"] = np.where(hi14 > lo14, (hi14 - c) / (hi14 - lo14) * -100, np.nan)

    # 布林通道(20 天、2 倍母體標準差)
    mid, sd = _roll(g, c, 20, "mean"), _roll(g, c, 20, "std", ddof=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["bb_pct_b"] = np.where(sd > 0, (c - (mid - 2 * sd)) / (4 * sd), np.nan)
    out["bb_width"] = 4 * sd / mid

    # ATR(Wilder,14 天),除以收盤價
    tr = pd.concat([h - low, (h - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1, skipna=False)
    tr = tr.where(prev_c.notna(), h - low)                  # 每檔的第一天沒有前一天收盤
    out["atr_14"] = _ewm(g, tr, 1 / 14, 14) / c

    log_ret = np.log(c / prev_c)
    out["volatility_20"] = _roll(g, log_ret, 20, "std")

    # CCI(20 天)
    tp = (h + low + c) / 3
    tp_ma = _roll(g, tp, 20, "mean")
    mad = pd.Series(np.nan, index=d.index)
    for _, idx in d.groupby("code", sort=False).indices.items():
        mad.iloc[idx] = _mean_abs_dev(tp.to_numpy()[idx], 20)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["cci_20"] = np.where(mad > 0, (tp - tp_ma) / (0.015 * mad), np.nan)

    # 量比:今天的成交金額 ÷ 前 n 天的平均(不含今天)
    prev_amt = amt.groupby(g, sort=False).shift(1)
    for n in (5, 20):
        base = _roll(g, prev_amt, n, "mean")
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"turnover_ratio_{n}"] = np.where(base > 0, amt / base, np.nan)

    out["high_gap_60"] = c / _roll(g, h, 60, "max") - 1

    # 背離:價格創新高,指標卻沒跟著變高(頂背離);量能用成交金額比較兩段期間的平均(價漲量縮)
    a, b = _two_peaks(c.to_numpy(), d.groupby("code", sort=False).cumcount().to_numpy())
    has = a >= 0

    def at(values, idx):
        v = np.full(len(idx), np.nan)
        v[has] = np.asarray(values, dtype=float)[idx[has]]
        return v

    out["price_hh_20"] = at(c, a) / at(c, b) - 1
    for col, src in (("div_rsi_20", "rsi_14"), ("div_macd_20", "macd"), ("div_kd_20", "kd_k")):
        out[col] = at(out[src], a) - at(out[src], b)
    recent_amt = _roll(g, amt, 5, "mean")
    prior_amt = _roll(g, amt, 20, "mean").groupby(g, sort=False).shift(5)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["div_turnover_20"] = np.where((recent_amt > 0) & (prior_amt > 0), np.log(recent_amt / prior_amt), np.nan)
    divs = out[["div_rsi_20", "div_macd_20", "div_kd_20", "div_turnover_20"]]
    count = (divs < 0).sum(axis=1).where(out["price_hh_20"] > 0, 0).astype(float)
    out["bear_div_count"] = count.where(out["price_hh_20"].notna() & divs.notna().all(axis=1))
    return out[["code", "date", *FEATURES]]
