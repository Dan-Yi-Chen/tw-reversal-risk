"""Frozen event definition; no outcome labels are generated here."""
import numpy as np
import pandas as pd
EVENT_WINDOW=5
EVENT_RISE=0.15

def _prepare(px: pd.DataFrame, need_high_low: bool = False) -> pd.DataFrame:
    need = ["code", "date", "adj_close"] + (["adj_high", "adj_low"] if need_high_low else [])
    missing = [c for c in need if c not in px.columns]
    if missing:
        raise KeyError(f"缺少欄位 {missing}。請用 `load_prices(adjust=True)` 的輸出,不要用未還原價")
    d = px.loc[px["adj_close"].notna(), need].sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)
    d["_pos"] = g.cumcount()                                   # 這一檔的第幾列
    d["_left"] = g["code"].transform("size") - 1 - d["_pos"]   # 這一檔後面還有幾列
    return d

def find_events(px: pd.DataFrame) -> pd.DataFrame:
    """急漲後第一根下跌的事件。每列一個事件,`date` 是做預測的那一天(t+1)。"""
    d = _prepare(px)
    c = d["adj_close"].to_numpy(float)
    pos, left = d["_pos"].to_numpy(), d["_left"].to_numpy()
    n = EVENT_WINDOW
    rmax = pd.Series(c).rolling(n + 1, min_periods=n + 1).max().to_numpy(copy=True)
    rmax[pos < n] = np.nan                       # 視窗不能跨到上一檔股票
    lag = np.full_like(c, np.nan)
    lag[n:] = c[:-n]
    lag[pos < n] = np.nan
    nxt = np.full_like(c, np.nan)
    nxt[:-1] = c[1:]
    nxt[left < 1] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.flatnonzero(np.isclose(c, rmax) & (c / lag - 1 >= EVENT_RISE) & (nxt < c))
    return pd.DataFrame({
        "code": d["code"].to_numpy()[t + 1],
        "date": d["date"].to_numpy()[t + 1],          # 預測日 t+1
        "peak_date": d["date"].to_numpy()[t],         # 高點 t
        "rise_5d": c[t] / lag[t] - 1,                 # 高點前 5 天的漲幅
        "first_drop": c[t + 1] / c[t] - 1,            # 第一根下跌的跌幅(負數)
    })
