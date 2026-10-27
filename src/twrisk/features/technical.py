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
    "adx_14": ("DMI", "DX = |+DI − −DI| / (+DI + −DI) × 100;ADX = DX 的 Wilder 平滑(14 天)"),
    "di_plus_14": ("DMI", "+DI = +DM 的 Wilder 平滑 / 真實區間的 Wilder 平滑 × 100;+DM = 今天最高 − 昨天最高(比 −DM 大且 > 0 才算)"),
    "di_minus_14": ("DMI", "−DI 同上;−DM = 昨天最低 − 今天最低(比 +DM 大且 > 0 才算)"),
    "mfi_14": ("MFI 資金流量", "14 天裡典型價上漲日的成交金額 / (上漲日 + 下跌日的成交金額) × 100;都沒漲跌記 50"),
    "psy_12": ("心理線 PSY", "近 12 天上漲的天數 / 12 × 100"),
    "ar_26": ("AR 人氣指標", "26 天 Σ(high − open) / Σ(open − low) × 100"),
    "br_26": ("BR 意願指標", "26 天 Σ max(high − 昨收, 0) / Σ max(昨收 − low, 0) × 100"),
    "flow_ratio_20": ("能量潮 OBV", "近 20 天 (上漲日成交金額 − 下跌日成交金額) / 總成交金額,−1 ~ 1"),
    "k_body": ("K 棒", "實體 (close − open) / (high − low);紅 K 為正、黑 K 為負;一字線記 0"),
    "k_upper": ("K 棒", "上影線 (high − max(open, close)) / (high − low);一字線記 0"),
    "k_lower": ("K 棒", "下影線 (min(open, close) − low) / (high − low);一字線記 0"),
    "gap_1": ("跳空", "open / 昨天收盤 − 1"),
    # 背離:比較兩個高點 —— 最近 5 天收盤最高的那天,和再往前 20 天(6~25 天前)收盤最高的那天
    "price_hh_20": ("背離", "最近高點的收盤 / 前一個高點的收盤 − 1;> 0 表示價格創新高"),
    "div_rsi_20": ("背離", "rsi_14 在最近高點那天 − 在前一個高點那天;價格創高而這個 < 0 = RSI 頂背離"),
    "div_macd_20": ("背離", "macd 在最近高點那天 − 在前一個高點那天;價格創高而這個 < 0 = MACD 頂背離"),
    "div_kd_20": ("背離", "kd_k 在最近高點那天 − 在前一個高點那天;價格創高而這個 < 0 = KD 頂背離"),
    "div_turnover_20": ("背離(價量)", "log(最近 5 天平均成交金額 / 前 20 天平均成交金額);價格創高而這個 < 0 = 價漲量縮"),
    "bear_div_count": ("背離", "價格創高時,RSI、MACD、K、成交金額有幾個沒跟著變高(0~4);價格沒創高記 0"),
    # 週 K:之前完整的週 + 本週到今天為止這一根(還沒走完的週 K),公式跟日 K 一樣、單位換成週
    "w_ret_1": ("週 K 報酬率", "close / 上週收盤 − 1(本週到今天的漲跌)"),
    "w_ret_4": ("週 K 報酬率", "close / 4 週前的週收盤 − 1"),
    "w_ret_13": ("週 K 報酬率", "close / 13 週前的週收盤 − 1(約一季)"),
    "w_ma_gap_10": ("週 K 均線乖離", "close / 10 週均線 − 1"),
    "w_ma_gap_20": ("週 K 均線乖離", "close / 20 週均線 − 1"),
    "w_rsi_14": ("週 K RSI", "週收盤的 RSI,14 週,Wilder 平滑"),
    "w_macd": ("週 K MACD", "週收盤的 (EMA12 − EMA26) / close"),
    "w_macd_hist": ("週 K MACD", "w_macd − 它的 EMA9(同樣除以 close)"),
    "w_kd_k": ("週 K KD", "9 週的 RSV,K = 2/3 × 上週 K + 1/3 × RSV"),
    "w_kd_d": ("週 K KD", "D = 2/3 × 上週 D + 1/3 × K"),
    "w_bb_pct_b": ("週 K 布林通道", "(close − 下軌) / (上軌 − 下軌),20 週、2 倍標準差"),
    "w_turnover_ratio_4": ("週 K 量比", "本週平均每天成交金額 / 前 4 週平均每天成交金額"),
    "w_high_gap_52": ("週 K 離前高", "close / 52 週最高價 − 1"),
    "w_ma_gap_5": ("週 K 均線乖離", "close / 5 週均線 − 1"),
    "w_cci_20": ("週 K CCI", "同 cci_20,20 週"),
    "w_williams_r_14": ("週 K 威廉指標", "同 williams_r_14,14 週"),
    "w_atr_14": ("週 K ATR", "同 atr_14,14 週"),
    "w_bb_width": ("週 K 布林通道", "同 bb_width,20 週"),
    "w_volatility_20": ("週 K 歷史波動度", "近 20 週週對數報酬的標準差"),
    "w_adx_14": ("週 K DMI", "同 adx_14,14 週"),
    "w_di_plus_14": ("週 K DMI", "同 di_plus_14,14 週"),
    "w_di_minus_14": ("週 K DMI", "同 di_minus_14,14 週"),
    "w_mfi_14": ("週 K MFI", "同 mfi_14,14 週"),
    "w_psy_12": ("週 K 心理線", "近 12 週上漲的週數 / 12 × 100"),
    "w_ar_26": ("週 K AR", "同 ar_26,26 週"),
    "w_br_26": ("週 K BR", "同 br_26,26 週"),
    "w_flow_ratio_20": ("週 K 能量潮", "同 flow_ratio_20,20 週"),
    "w_k_body": ("週 K 棒", "本週到今天這根週 K 的實體"),
    "w_k_upper": ("週 K 棒", "本週到今天這根週 K 的上影線"),
    "w_k_lower": ("週 K 棒", "本週到今天這根週 K 的下影線"),
    "w_gap_1": ("週 K 跳空", "本週開盤 / 上週收盤 − 1"),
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


def _rsi(g, c: pd.Series, prev_c: pd.Series, n: int = 14) -> np.ndarray:
    """RSI(Wilder):平均漲幅 / 平均跌幅;都沒跌是 100,都沒動(一字線)是 50。"""
    delta = c - prev_c
    up = _ewm(g, delta.clip(lower=0), 1 / n, n)
    down = _ewm(g, (-delta).clip(lower=0), 1 / n, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(down > 0, 100 - 100 / (1 + up / down),
                        np.where(up > 0, 100.0, np.where(up.notna(), 50.0, np.nan)))


def _mean_abs_dev(values: np.ndarray, n: int) -> np.ndarray:
    """滾動平均絕對偏差(CCI 用)。前 n−1 列是空值。"""
    out = np.full(len(values), np.nan)
    if len(values) >= n:
        w = np.lib.stride_tricks.sliding_window_view(values, n)
        out[n - 1:] = np.abs(w - w.mean(axis=1, keepdims=True)).mean(axis=1)
    return out


# ---- 日 K、週 K 共用的公式(輸入是 numpy 陣列;週 K 把一週當成一根 K 棒套同一套公式) --------------------
def _true_range(h, low, pc):
    tr = np.maximum(np.maximum(h - low, np.abs(h - pc)), np.abs(low - pc))
    return np.where(np.isnan(pc), h - low, tr)                  # 第一根沒有前一根收盤


def _dm(h, low, ph, pl):
    """+DM、−DM:今天最高比昨天高多少、今天最低比昨天低多少,只留比較大的那一邊。"""
    up, dn = h - ph, pl - low
    with np.errstate(invalid="ignore"):
        pdm = np.where((up > dn) & (up > 0), up, 0.0)
        mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    bad = np.isnan(up) | np.isnan(dn)
    pdm[bad] = mdm[bad] = np.nan
    return pdm, mdm


def _dx(dip, dim):
    s = dip + dim
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(s > 0, 100 * np.abs(dip - dim) / s, np.where(np.isnan(s), np.nan, 0.0))


def _money_flows(tp, ptp, amt):
    """典型價上漲日、下跌日的成交金額(MFI 用);持平的日子兩邊都是 0。"""
    with np.errstate(invalid="ignore"):
        pos, neg = np.where(tp > ptp, amt, 0.0), np.where(tp < ptp, amt, 0.0)
    bad = np.isnan(tp) | np.isnan(ptp) | np.isnan(amt)
    pos[bad] = neg[bad] = np.nan
    return pos, neg


def _mfi(pos_sum, neg_sum):
    s = pos_sum + neg_sum
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(s > 0, 100 * pos_sum / s, np.where(np.isnan(s), np.nan, 50.0))


def _ratio(a, b, scale=1.0):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, scale * a / b, np.nan)


def _k_bar(o, h, low, c):
    """K 棒的實體、上影線、下影線,都除以當根的高低差;一字線(高 = 低)記 0。"""
    rng = h - low
    with np.errstate(divide="ignore", invalid="ignore"):
        parts = [np.where(rng > 0, x / rng, 0.0) for x in (c - o, h - np.maximum(o, c), np.minimum(o, c) - low)]
    bad = np.isnan(rng) | np.isnan(o) | np.isnan(c)
    for p in parts:
        p[bad] = np.nan
    return parts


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


def _weekly(d: pd.DataFrame) -> dict[str, np.ndarray]:
    """週 K 指標。每天看到的週線 = 之前完整的週 + 本週到今天為止這一根(跟看盤軟體一樣),
    所以每個值都只用到當天收盤為止的資料;到了週五(本週最後一個交易日),就等於用完整週 K 算的值。

    做法:先用完整的週算出「到上週為止」的狀態(EMA、滾動視窗),再把本週到今天這一根接上去。
    """
    c = d["adj_close"].to_numpy(float)
    week = d["date"].dt.to_period("W-SUN")                      # 週一到週日算一週
    wid = ((d["code"] != d["code"].shift()) | (week != week.shift())).cumsum().to_numpy() - 1
    by_week = pd.Series(wid)
    hi_sofar = d["adj_high"].groupby(wid).cummax().to_numpy()   # 本週到今天的最高、最低、成交金額、天數
    lo_sofar = d["adj_low"].groupby(wid).cummin().to_numpy()
    amt = d["turnover_twd"]
    amt_sofar = amt.groupby(wid).cumsum().where(~amt.isna().groupby(wid).cummax()).to_numpy()
    days_sofar = by_week.groupby(wid).cumcount().to_numpy() + 1
    o_sofar = pd.Series(np.where(days_sofar == 1, d["adj_open"].to_numpy(float), np.nan)).groupby(wid).ffill().to_numpy()

    last = np.r_[wid[1:] != wid[:-1], True]                     # 每週最後一個交易日 = 完整的週 K
    gw = d["code"].to_numpy()[last]
    close_w, high_w, low_w, open_w = c[last], hi_sofar[last], lo_sofar[last], o_sofar[last]
    amt_w, days_w = amt_sofar[last], days_sofar[last].astype(float)
    nth = pd.Series(gw).groupby(gw, sort=False).cumcount().to_numpy()[wid]   # 今天是這檔股票的第幾週(從 0 起)

    def weekly(values) -> pd.Series:
        return pd.Series(np.asarray(values, dtype=float)).groupby(gw, sort=False)

    def before(values, k=1) -> np.ndarray:
        """完整週的序列往後挪 k 週,再對到每一天:= 這一天往前數第 k 個完整週的值。"""
        return weekly(values).shift(k).to_numpy()[wid]

    def roll(values, n, how, **kw):
        return weekly(values).transform(lambda s: getattr(s.rolling(n, min_periods=n), how)(**kw)).to_numpy()

    def ema_state(values, alpha):
        return weekly(values).transform(lambda s: s.ewm(alpha=alpha, adjust=False).mean()).to_numpy()

    def ema_now(x, state_prev, alpha):
        """把今天的值接到上週為止的 EMA 後面;還沒有上週狀態就從今天開始。"""
        return np.where(np.isnan(state_prev), x, alpha * x + (1 - alpha) * state_prev)

    out = {}
    for k in (1, 4, 13):
        out[f"w_ret_{k}"] = c / before(close_w, k) - 1

    # 均線、布林:前幾週的平均與離差 + 今天這一根(Welford 更新,數值穩定)
    m9 = before(roll(close_w, 9, "mean"))
    out["w_ma_gap_10"] = c / ((9 * m9 + c) / 10) - 1
    m19, var19 = before(roll(close_w, 19, "mean")), before(roll(close_w, 19, "var", ddof=0))
    m20 = m19 + (c - m19) / 20
    sd20 = np.sqrt(np.maximum(var19 * 19 + (c - m19) * (c - m20), 0) / 20)
    out["w_ma_gap_20"] = c / m20 - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        out["w_bb_pct_b"] = np.where(sd20 > 0, (c - (m20 - 2 * sd20)) / (4 * sd20), np.nan)

    # RSI(14 週):第一週沒有漲跌,所以要第 15 週才有值
    delta_w = close_w - weekly(close_w).shift(1).to_numpy()
    delta = c - before(close_w)
    up = ema_now(np.maximum(delta, 0), before(ema_state(np.maximum(delta_w, 0), 1 / 14)), 1 / 14)
    down = ema_now(np.maximum(-delta, 0), before(ema_state(np.maximum(-delta_w, 0), 1 / 14)), 1 / 14)
    up[np.isnan(delta)] = down[np.isnan(delta)] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = np.where(down > 0, 100 - 100 / (1 + up / down),
                       np.where(up > 0, 100.0, np.where(~np.isnan(up), 50.0, np.nan)))
    out["w_rsi_14"] = np.where(nth >= 14, rsi, np.nan)

    # MACD(12, 26, 9 週)
    def macd_line(e12, e26, n_weeks):
        return np.where(n_weeks >= 26, e12 - e26, np.nan)

    nth_w = nth[last]
    e12_w, e26_w = ema_state(close_w, 2 / 13), ema_state(close_w, 2 / 27)
    macd_w = macd_line(e12_w, e26_w, nth_w + 1)
    macd = macd_line(ema_now(c, before(e12_w), 2 / 13), ema_now(c, before(e26_w), 2 / 27), nth + 1)
    signal = ema_now(macd, before(ema_state(macd_w, 2 / 10)), 2 / 10)
    out["w_macd"] = macd / c
    out["w_macd_hist"] = np.where(nth >= 25 + 8, (macd - signal) / c, np.nan)

    # KD(9 週;9 週沒有高低差時 RSV 記 50)
    def rsv_of(close, hi9, lo9):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(hi9 > lo9, (close - lo9) / (hi9 - lo9) * 100, np.where(~np.isnan(hi9), 50.0, np.nan))

    rsv_w = rsv_of(close_w, roll(high_w, 9, "max"), roll(low_w, 9, "min"))
    rsv = rsv_of(c, np.fmax(before(roll(high_w, 8, "max")), hi_sofar), np.fmin(before(roll(low_w, 8, "min")), lo_sofar))
    rsv[nth < 8] = np.nan                                        # np.fmax 會把空值當成沒有,9 週不夠要再擋一次
    k_w = ema_state(rsv_w, 1 / 3)
    out["w_kd_k"] = k_now = ema_now(rsv, before(k_w), 1 / 3)
    out["w_kd_d"] = ema_now(k_now, before(ema_state(k_w, 1 / 3)), 1 / 3)

    base = before(roll(amt_w, 4, "sum")) / before(roll(days_w, 4, "sum"))
    with np.errstate(divide="ignore", invalid="ignore"):
        out["w_turnover_ratio_4"] = np.where(base > 0, amt_sofar / days_sofar / base, np.nan)
    hi52 = np.where(nth >= 51, np.fmax(before(roll(high_w, 51, "max")), hi_sofar), np.nan)
    out["w_high_gap_52"] = c / hi52 - 1

    # ---- 以下每個週 K 指標都對應一個同名的日 K 指標,公式一樣 ----
    def total(x_w, x_now, n):
        """前 n−1 個完整週 + 今天這一根的總和;不滿 n 週是空值。"""
        return before(roll(x_w, n - 1, "sum")) + x_now

    def shifted(x_w):
        return weekly(x_w).shift(1).to_numpy()                     # 每個完整週的「上一週」

    pc_w, ph_w, pl_w = shifted(close_w), shifted(high_w), shifted(low_w)
    pc, ph, pl = before(close_w), before(high_w), before(low_w)

    m4 = before(roll(close_w, 4, "mean"))
    out["w_ma_gap_5"] = c / ((4 * m4 + c) / 5) - 1
    out["w_bb_width"] = 4 * sd20 / m20

    hi14 = np.where(nth >= 13, np.fmax(before(roll(high_w, 13, "max")), hi_sofar), np.nan)
    lo14 = np.where(nth >= 13, np.fmin(before(roll(low_w, 13, "min")), lo_sofar), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["w_williams_r_14"] = np.where(hi14 > lo14, (hi14 - c) / (hi14 - lo14) * -100, np.nan)

    # 波動度:前 19 週的週對數報酬 + 本週到今天(樣本標準差,Welford 更新)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr_w, lr = np.log(close_w / pc_w), np.log(c / pc)
    lm19, lv19 = before(roll(lr_w, 19, "mean")), before(roll(lr_w, 19, "var", ddof=0))
    lm20 = lm19 + (lr - lm19) / 20
    out["w_volatility_20"] = np.sqrt(np.maximum(lv19 * 19 + (lr - lm19) * (lr - lm20), 0) / 19)

    # CCI(20 週):平均絕對偏差要用到整個視窗,分批把前 19 週撈出來算
    tp_w, tp = (high_w + low_w + close_w) / 3, (hi_sofar + lo_sofar + c) / 3
    tp_ma = (19 * before(roll(tp_w, 19, "mean")) + tp) / 20
    mad = np.full(len(c), np.nan)
    rows, offs = np.flatnonzero(nth >= 19), np.arange(19, 0, -1)
    for s in range(0, len(rows), 200_000):
        r = rows[s:s + 200_000]
        win = np.concatenate([tp_w[wid[r][:, None] - offs], tp[r][:, None]], axis=1)
        mad[r] = np.abs(win - win.mean(axis=1, keepdims=True)).mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["w_cci_20"] = np.where(mad > 0, (tp - tp_ma) / (0.015 * mad), np.nan)

    # ATR、DMI(Wilder,14 週)
    tr_w, tr = _true_range(high_w, low_w, pc_w), _true_range(hi_sofar, lo_sofar, pc)
    s_tr_w = ema_state(tr_w, 1 / 14)
    s_tr = ema_now(tr, before(s_tr_w), 1 / 14)
    out["w_atr_14"] = np.where(nth >= 13, s_tr / c, np.nan)
    (pdm_w, mdm_w), (pdm, mdm) = _dm(high_w, low_w, ph_w, pl_w), _dm(hi_sofar, lo_sofar, ph, pl)
    s_p_w, s_m_w = ema_state(pdm_w, 1 / 14), ema_state(mdm_w, 1 / 14)
    s_tr2_w = ema_state(np.where(np.isnan(pc_w), np.nan, tr_w), 1 / 14)     # DMI 的真實區間從第 2 週開始
    s_tr2 = ema_now(tr, before(s_tr2_w), 1 / 14)
    dip_w = np.where(nth_w >= 14, _ratio(s_p_w, s_tr2_w, 100), np.nan)
    dim_w = np.where(nth_w >= 14, _ratio(s_m_w, s_tr2_w, 100), np.nan)
    dip = np.where(nth >= 14, _ratio(ema_now(pdm, before(s_p_w), 1 / 14), s_tr2, 100), np.nan)
    dim = np.where(nth >= 14, _ratio(ema_now(mdm, before(s_m_w), 1 / 14), s_tr2, 100), np.nan)
    out["w_adx_14"] = np.where(nth >= 27, ema_now(_dx(dip, dim), before(ema_state(_dx(dip_w, dim_w), 1 / 14)), 1 / 14),
                               np.nan)
    out["w_di_plus_14"], out["w_di_minus_14"] = dip, dim

    (pos_w, neg_w), (pos, neg) = _money_flows(tp_w, shifted(tp_w), amt_w), _money_flows(tp, before(tp_w), amt_sofar)
    out["w_mfi_14"] = _mfi(total(pos_w, pos, 14), total(neg_w, neg, 14))
    up_w = np.where(np.isnan(pc_w), np.nan, (close_w > pc_w).astype(float))
    up = np.where(np.isnan(pc), np.nan, (c > pc).astype(float))
    out["w_psy_12"] = total(up_w, up, 12) / 12 * 100
    out["w_ar_26"] = _ratio(total(high_w - open_w, hi_sofar - o_sofar, 26), total(open_w - low_w, o_sofar - lo_sofar, 26), 100)
    out["w_br_26"] = _ratio(total(np.maximum(high_w - pc_w, 0), np.maximum(hi_sofar - pc, 0), 26),
                            total(np.maximum(pc_w - low_w, 0), np.maximum(pc - lo_sofar, 0), 26), 100)
    out["w_flow_ratio_20"] = _ratio(total(np.sign(close_w - pc_w) * amt_w, np.sign(c - pc) * amt_sofar, 20),
                                    total(amt_w, amt_sofar, 20))
    out["w_k_body"], out["w_k_upper"], out["w_k_lower"] = _k_bar(o_sofar, hi_sofar, lo_sofar, c)
    out["w_gap_1"] = o_sofar / pc - 1
    return out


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

    out["rsi_14"] = _rsi(g, c, prev_c)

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

    def series(values):
        return pd.Series(np.asarray(values, dtype=float), index=d.index)

    hv, lv, cv, pcv = h.to_numpy(), low.to_numpy(), c.to_numpy(), prev_c.to_numpy()
    # DMI(Wilder,14 天):+DI、−DI 看漲跌哪一邊比較強,ADX 看趨勢強不強(不分方向)
    pdm, mdm = _dm(hv, lv, h.groupby(g, sort=False).shift(1).to_numpy(), low.groupby(g, sort=False).shift(1).to_numpy())
    s_tr = _ewm(g, tr.where(prev_c.notna()), 1 / 14, 14).to_numpy()   # 跟 DM 一樣從第 2 天開始,DI 才不會超過 100
    dip = _ratio(_ewm(g, series(pdm), 1 / 14, 14).to_numpy(), s_tr, 100)
    dim = _ratio(_ewm(g, series(mdm), 1 / 14, 14).to_numpy(), s_tr, 100)
    out["adx_14"] = _ewm(g, series(_dx(dip, dim)), 1 / 14, 14)
    out["di_plus_14"], out["di_minus_14"] = dip, dim

    pos, neg = _money_flows(tp.to_numpy(), tp.groupby(g, sort=False).shift(1).to_numpy(), amt.to_numpy())
    out["mfi_14"] = _mfi(_roll(g, series(pos), 14, "sum").to_numpy(), _roll(g, series(neg), 14, "sum").to_numpy())
    up_day = np.where(np.isnan(pcv), np.nan, (cv > pcv).astype(float))
    out["psy_12"] = _roll(g, series(up_day), 12, "sum") / 12 * 100
    out["ar_26"] = _ratio(_roll(g, h - o, 26, "sum"), _roll(g, o - low, 26, "sum"), 100)
    out["br_26"] = _ratio(_roll(g, (h - prev_c).clip(lower=0), 26, "sum"),
                          _roll(g, (prev_c - low).clip(lower=0), 26, "sum"), 100)
    out["flow_ratio_20"] = _ratio(_roll(g, np.sign(c - prev_c) * amt, 20, "sum"), _roll(g, amt, 20, "sum"))
    out["k_body"], out["k_upper"], out["k_lower"] = _k_bar(o.to_numpy(), hv, lv, cv)
    out["gap_1"] = o / prev_c - 1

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

    for col, values in _weekly(d).items():
        out[col] = values
    return out[["code", "date", *FEATURES]]
