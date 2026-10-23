"""評估:指標、以日期為單位的重抽樣信賴區間、不用特徵的基準線 —— 共用區。

    from twrisk.labels import find_events, make_labels, MAIN
    from twrisk.evaluate import feature_free_baselines, fold_metrics

    ev = find_events(px)
    main = make_labels(px, MAIN, at=ev)
    print(feature_free_baselines(ev, main))      # 每一輪、每條基準線的 AUROC / PR-AUC / 正確率

    # 自己的模型:同一套切法,每一輪拿驗證段的分數算
    for name, tr, va in walk_forward(main):
        model.fit(X[tr], y[tr])
        print(name, fold_metrics(y[va], model.predict_proba(X[va]), main.loc[va, "date"]))

## 為什麼要有不用特徵的基準線

模型的 AUROC 要跟「什麼都不學」比才有意義。三條基準線:

- **猜多數類**:永遠猜訓練期比較多的那一類。正確率就是任何模型至少要贏的數字。
- **打亂標籤**:隨機分數,AUROC 應該在 0.5 附近 —— 不在的話,是評估流程本身有問題。
- **事件本身的單一規則**:只用事件定義裡的兩個數字(高點前 5 天的漲幅、第一根下跌的跌幅)排序,
  方向在訓練期決定。模型如果贏不了這兩條規則,就代表它沒有學到事件之外的東西。

## 為什麼信賴區間要按日期重抽

同一天常常有好幾個事件(大盤急漲時一起出現),它們的結果高度相關。把事件當成互相獨立來重抽,
信賴區間會窄得太樂觀。這裡整天整天地重抽:抽到某一天,那天的事件全部一起進來。

🔴 這裡只用開發期(2019–2023)的三輪驗證。2024 年以後的測試期**整個專題只評估一次**,不在這裡。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .splits import walk_forward

RULES = {"rise_5d": "高點前 5 天的漲幅", "first_drop": "第一根下跌的跌幅"}


def auroc(y, score) -> float:
    """二元 AUROC(Mann–Whitney,同分算一半)。只有一類時回 NaN。"""
    y = np.asarray(y, dtype=float)
    s = np.asarray(score, dtype=float)
    pos, neg = y == 1, y == 0
    n1, n0 = int(pos.sum()), int(neg.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(s[pos | neg]).rank(method="average").to_numpy()
    return float((r[pos[pos | neg]].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y, score) -> float:
    """PR 曲線下面積(average precision)。隨機分數的期望值 = 正類比例。"""
    y = np.asarray(y, dtype=float)
    s = np.asarray(score, dtype=float)
    order = np.argsort(-s, kind="stable")
    hit, s = (y[order] == 1).astype(float), s[order]
    if not hit.any():
        return float("nan")
    # 同分的一起算(門檻只能切在不同的分數之間),全部同分時就等於正類比例
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp = np.cumsum(hit)[last]
    precision, recall = tp / (last + 1), tp / hit.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def macro_auroc(y, scores) -> float:
    """多類 AUROC:每一類對其他類算一次再平均(one-vs-rest)。scores 是 (n, 類別數)。"""
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    return float(np.nanmean([auroc((y == k).astype(int), scores[:, k]) for k in range(scores.shape[1])]))


def _score_metric(y, score):
    score = np.asarray(score, dtype=float)
    return auroc(y, score) if score.ndim == 1 else macro_auroc(y, score)


def bootstrap_ci(y, score, dates, n_boot: int = 1000, seed: int = 0, level: float = 0.95):
    """AUROC 的信賴區間,**整天整天**重抽(同一天的事件一起進出)。"""
    y, score, dates = np.asarray(y), np.asarray(score, dtype=float), pd.to_datetime(np.asarray(dates))
    codes, uniq = pd.factorize(dates)
    rows = [np.flatnonzero(codes == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        pick = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        stats.append(_score_metric(y[pick], score[pick]))
    lo, hi = np.nanquantile(stats, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def fold_metrics(y, score, dates, n_boot: int = 1000, seed: int = 0) -> dict:
    """一輪驗證的指標。二元:score 是正類(y = 1)的分數;多類:score 是 (n, 類別數)。"""
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    lo, hi = bootstrap_ci(y, score, dates, n_boot, seed) if n_boot else (np.nan, np.nan)
    out = {"n": len(y), "auroc": _score_metric(y, score), "auroc_lo": lo, "auroc_hi": hi}
    if score.ndim == 1:
        out.update(pr_auc=average_precision(y, score), base_rate=float((y == 1).mean()))
    return out


def feature_free_baselines(events: pd.DataFrame, labels: pd.DataFrame, folds=None,
                           n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """三條不用特徵的基準線,在開發期每一輪驗證上的成績。

    events = find_events() 的輸出(要有 rise_5d、first_drop);labels = make_labels(…, at=events)。
    主標籤是二元(y = 1 是反轉);SOTA 標籤是三類,AUROC 用 one-vs-rest 平均。
    回傳每一輪 × 每條基準線一列:auroc(含信賴區間)、pr_auc、正確率(猜多數類那條才有)。
    """
    d = labels.merge(events[["code", "date", *RULES]], on=["code", "date"], how="left", validate="one_to_one")
    folds = walk_forward(d) if folds is None else folds
    classes = np.sort(d["y"].dropna().astype(int).unique())
    multi = len(classes) > 2
    rng = np.random.default_rng(seed)
    rows = []
    for name, tr, va in folds:
        y_tr, y_va = d.loc[tr, "y"].astype(int).to_numpy(), d.loc[va, "y"].astype(int).to_numpy()
        dates = d.loc[va, "date"].to_numpy()
        major = int(pd.Series(y_tr).mode().iloc[0])

        def add(baseline, score, accuracy=np.nan):
            rows.append({"fold": name, "baseline": baseline, **fold_metrics(y_va, score, dates, n_boot, seed),
                         "accuracy": accuracy})

        n = len(y_va)
        const = np.zeros((n, len(classes))) if multi else np.zeros(n)
        add("majority", const, accuracy=float((y_va == major).mean()))
        add("shuffled", rng.random((n, len(classes))) if multi else rng.random(n))
        for rule in RULES:
            x_tr, x_va = d.loc[tr, rule].to_numpy(float), d.loc[va, rule].to_numpy(float)
            if multi:   # 每一類各自決定方向:訓練期 AUROC < 0.5 就反過來
                cols = [x_va if auroc((y_tr == k).astype(int), x_tr) >= 0.5 else -x_va for k in classes]
                add(rule, np.column_stack(cols))
            else:
                sign = 1.0 if auroc(y_tr, x_tr) >= 0.5 else -1.0
                add(rule, sign * x_va)
    out = pd.DataFrame(rows)
    out.attrs["rules"] = RULES
    return out


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """基準線 × 驗證年的 AUROC 一覽(加上三輪平均),方便貼進報告。"""
    t = table.assign(year=table["fold"].str.extract(r"valid (\d{4})")[0])
    wide = t.pivot(index="baseline", columns="year", values="auroc")
    wide["mean"] = wide.mean(axis=1)
    return wide.loc[[b for b in ("majority", "shuffled", *RULES) if b in wide.index]]
