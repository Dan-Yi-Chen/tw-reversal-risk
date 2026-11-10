"""LSTM 用的價量序列 —— 共用區。

    from twdata import load_prices
    from twrisk.labels import find_events, make_labels, MAIN
    from twrisk.sequences import event_sequences, SEQ_CHANNELS
    from twrisk.splits import walk_forward

    px = load_prices(adjust=True)
    lab = make_labels(px, MAIN, at=find_events(px))
    X, info = event_sequences(px, lab)       # X:(事件數, 60, 5),跟 lab 一列對一列
    for name, tr, va in walk_forward(lab):   # tr、va 是對齊 lab 的布林陣列,X 直接用
        X_tr, y_tr = X[tr], lab.loc[tr, "y"].astype(int).to_numpy()

## 每個事件拿到什麼

到**預測日(t+1,第一根下跌那天)為止**的最後 60 個交易日,一天 5 個數字(`SEQ_CHANNELS`):

| 欄 | 內容 |
|---|---|
| 0 open、1 high、2 low、3 close | log(那天的還原價 / t+1 的還原收盤價);最後一天的 close 一定是 0 |
| 4 turnover | log(1 + 那天的成交金額) − 這 60 天的平均 |

- 第 0 天最舊,第 59 天就是 t+1。**不會用到 t+1 之後的任何一列**(`tests/test_sequences.py` 有測)。
- 歷史不夠 60 天(例如剛上市、資料從 2019-01-02 開始)的事件,前面不夠的部分是空值;
  `info["n_days"]` 是真的有資料的天數。要補 0 還是遮罩,由用的人決定。
- 沒有價格的日子(只有零股成交)不算一天,跟標籤、技術指標一樣。
- 量能用成交金額,不用股數:股票分割(面額變更)會讓股數一次變 10 倍,金額不會。

## 為什麼價格要除以 t+1 的收盤價

還原價是從最新的資料往回推的:t+1 之後才發生的除權息,也會把 t+1 以前的還原價整段乘上一個比例。
所以還原價的「水準」其實偷看到了未來的除權息。除以同一個視窗裡的 t+1 收盤之後,這個比例會消掉
(`test_future_corporate_action_does_not_change_sequences` 有測)。**不要把還原價的原始水準直接餵給模型。**
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEQ_LEN = 60
SEQ_CHANNELS = ("open", "high", "low", "close", "turnover")
_PRICE = ["adj_open", "adj_high", "adj_low", "adj_close"]
_COLS = ["code", "date", *_PRICE, "turnover_twd"]


def event_sequences(px: pd.DataFrame, events: pd.DataFrame, length: int = SEQ_LEN):
    """每個事件到預測日為止的最後 `length` 個交易日的價量 → (X, info)。

    px      `load_prices(adjust=True)` 的輸出
    events  要有 code、date(預測日),例如 `find_events(px)` 或 `make_labels(…, at=…)` 的輸出
    回傳    X:float32 陣列 (len(events), length, 5),欄位順序見 `SEQ_CHANNELS`,跟 events 一列對一列
            info:code、date、n_days(真的有資料的天數,最多 length)
    """
    missing = [c for c in _COLS if c not in px.columns]
    if missing:
        raise KeyError(f"缺少欄位 {missing}。請用 `load_prices(adjust=True)` 的輸出,不要用未還原價")
    if length < 1:
        raise ValueError(f"length 至少要 1,不是 {length}")
    d = px.loc[px["adj_close"].notna(), _COLS].sort_values(["code", "date"]).reset_index(drop=True)
    pos = d.groupby("code", sort=False).cumcount().to_numpy()          # 這一檔的第幾列

    key = d[["code", "date"]].reset_index().rename(columns={"index": "_row"})
    m = events[["code", "date"]].merge(key, on=["code", "date"], how="left")
    if m["_row"].isna().any():
        raise ValueError(f"`events` 裡有 {int(m['_row'].isna().sum())} 列在價格資料裡找不到 —— "
                         "事件和序列要用同一份 load_prices() 的輸出")
    idx = m["_row"].to_numpy(int)

    steps = np.arange(-(length - 1), 1)                    # −59 … 0;0 = 預測日
    ok = pos[idx][:, None] + steps[None, :] >= 0           # 不往前跨到上一檔股票
    rows = np.where(ok, idx[:, None] + steps[None, :], 0)  # 只會 ≤ idx:用不到預測日之後的列

    price = d[_PRICE].to_numpy(float, na_value=np.nan)[rows]               # (n, length, 4)
    price[~ok] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        price = np.log(price / price[:, -1:, 3:4])         # 除以預測日的收盤價

    vol = np.log1p(d["turnover_twd"].to_numpy(float, na_value=np.nan))[rows]   # 成交金額是 Int64,可能有空值
    vol[~ok] = np.nan
    have = ~np.isnan(vol)
    mean = np.where(have, vol, 0.0).sum(axis=1) / np.maximum(have.sum(axis=1), 1)
    vol = vol - mean[:, None]

    X = np.concatenate([price, vol[:, :, None]], axis=2).astype(np.float32)
    info = pd.DataFrame({"code": d["code"].to_numpy()[idx], "date": d["date"].to_numpy()[idx],
                         "n_days": ok.sum(axis=1)})
    return X, info
