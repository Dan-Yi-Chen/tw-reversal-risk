"""按時間切資料,並清掉標籤跨過切點的樣本(purging)—— 共用區。

    from twrisk.labels import find_events, make_labels, MAIN
    from twrisk.splits import walk_forward, final_split

    lab = make_labels(px, MAIN, at=find_events(px))
    for name, tr, va in walk_forward(lab):          # 開發期三輪:驗證 2021、2022、2023
        model.fit(X[tr], y[tr]); score(X[va], y[va])

## 為什麼要清掉跨界的樣本

標籤要看預測日之後好幾個交易日(主標籤 20 天、SOTA 標籤 29 天)。切點前最後一段的樣本,
它的標籤其實是看**下一段**的股價算出來的 —— 拿去訓練,等於先看過驗證或測試的答案。
規則只有一條:**訓練樣本的 `label_end` 必須早於下一段的第一天。**
用每個樣本自己的 `label_end` 判斷,而不是一律砍最後 20 天:停牌或只有零股成交的日子
會把 20 個交易日拉得很長,這種樣本也會被抓到。

驗證段之後的資料不會拿來訓練(永遠只用過去預測未來),所以不需要在驗證段後面再留間隔。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .labels import HOLDOUT_START

# 訓練從資料第一天開始用。2026-11 資料包往前補到 2016-01(原本 2019-01);驗證年不變。
DEV_START = pd.Timestamp("2016-01-01")
DEV_VALID_YEARS = (2021, 2022, 2023)


def _masks(labels: pd.DataFrame, cut: pd.Timestamp, stop: pd.Timestamp, start=DEV_START):
    date, end = labels["date"], labels["label_end"]
    has_y = labels["y"].notna()
    train = (date >= start) & (date < cut) & (end < cut) & has_y      # NaT 的 label_end 比較結果是 False
    test = (date >= cut) & (date < stop) & end.notna()
    return train.to_numpy(copy=True), test.to_numpy(copy=True)   # 複製一份才能改(pandas 3 是唯讀的)


def walk_forward(labels: pd.DataFrame, valid_years=DEV_VALID_YEARS, start=DEV_START):
    """開發期的滾動驗證。每一輪:valid 那一年之前全部拿來訓練(清掉跨界的)、那一年驗證。

    回傳 [(名稱, train_mask, valid_mask), ...],mask 對齊 `labels` 的列。
    只會用到 2023 年以前的資料;2024 年以後是測試期,不在這裡。
    """
    folds = []
    for yr in valid_years:
        cut, stop = pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(f"{yr + 1}-01-01")
        if stop > HOLDOUT_START:
            raise ValueError(f"驗證年 {yr} 碰到測試期({HOLDOUT_START.date()} 以後)—— 開發期只到 2023")
        tr, va = _masks(labels, cut, stop, start)
        va &= labels["y"].notna().to_numpy()
        folds.append((f"train ~{yr - 1} → valid {yr}", tr, va))
    return folds


def final_split(labels: pd.DataFrame, start=DEV_START):
    """最終評估:2024 年以前全部訓練(清掉跨界的)、2024 年以後測試。**整個專題只做一次。**

    測試期的 y 要用 `make_labels(..., include_holdout=True)` 才有值。
    """
    tr, te = _masks(labels, HOLDOUT_START, pd.Timestamp.max, start)
    if labels.loc[te, "y"].isna().all():
        raise ValueError("測試期的標籤都是空的 —— 最終評估時要用 make_labels(..., include_holdout=True)")
    te &= labels["y"].notna().to_numpy()
    return tr, te


def split_summary(labels: pd.DataFrame) -> pd.DataFrame:
    """每一輪的訓練 / 驗證筆數與被清掉的筆數(只看日期與筆數,不看標籤內容)。"""
    rows = []
    for yr in DEV_VALID_YEARS:
        cut = pd.Timestamp(f"{yr}-01-01")
        before = (labels["date"] >= DEV_START) & (labels["date"] < cut) & labels["label_end"].notna()
        tr, va = _masks(labels, cut, pd.Timestamp(f"{yr + 1}-01-01"))
        rows.append({"valid": yr, "train": int(tr.sum()), "purged": int(before.sum() - tr.sum()),
                     "valid_n": int(va.sum())})
    return pd.DataFrame(rows)
