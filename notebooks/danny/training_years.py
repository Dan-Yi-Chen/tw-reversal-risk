"""多了 2016–2018 年的訓練資料,開發期和測試期的 AUROC 各變多少?(docs/FINAL_TEST.md「跟第一次跑比」)

    pip install -e ".[models]"
    python notebooks/danny/training_years.py         # 約 1 分鐘

同一份資料包、同一批驗證／測試事件、同樣的特徵和標籤,只改「訓練用哪幾年」:
  A 訓練只用 2019 年以後的事件(= 舊資料包 9a226b0775d6 的訓練範圍)
  B 訓練從 2016 年開始(= 現在的做法)
開發期三輪(驗證 2021、2022、2023)和最終測試(2024 以後)各比一次,差距用整天重抽 1000 次的區間。
另外印出測試期跌幅規則的 PR-AUC(FINAL_TEST 主表要用),和只看到 2026-08-25 的事件(= 舊資料包的測試範圍)。
凍結的模型設定不動(LightGBM,技術指標 56 + 融資融券 10,種子 0/1/2)。只描述,不改任何設定。
測試期 2026-10-27 已經看過,這裡只是把同一個凍結模型的分數拆開看。
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from margin_and_mars import MARGIN, TECH, Ensemble, day_bootstrap_diff, lightgbm
from twdata import load_prices
from twrisk.evaluate import auroc, feature_free_baselines
from twrisk.features import margin_features, technical_features
from twrisk.labels import MAIN, find_events, make_labels
from twrisk.splits import final_split, walk_forward

COLS = TECH + MARGIN
CUT = pd.Timestamp("2019-01-01")


def main():
    sys.stdout.reconfigure(errors="replace")
    px = load_prices(adjust=True, with_margin=True)
    ev = find_events(px)
    feats = technical_features(px).merge(margin_features(px), on=["code", "date"], how="left")
    data = make_labels(px, MAIN, at=ev).merge(feats, on=["code", "date"], how="left")

    print("## 開發期:訓練只用 2019 年以後(A)vs 從 2016 年開始(B),同一批驗證事件")
    rows = []
    for name, tr, va in walk_forward(data):
        train, valid = data[tr], data[va]
        train_a = train[train["date"] >= CUT]
        y, d = valid["y"].astype(int).to_numpy(), valid["date"].to_numpy()
        sa = Ensemble(lightgbm, COLS).fit(train_a).score(valid)
        sb = Ensemble(lightgbm, COLS).fit(train).score(valid)
        diff = day_bootstrap_diff(y, sa, sb, d)
        rows.append((name[-4:], auroc(y, sa), auroc(y, sb)))
        print(f"  {name}:訓練 A {len(train_a):,} 個 / B {len(train):,} 個,驗證 {len(valid):,} 個;"
              f"AUROC A {auroc(y, sa):.3f}  B {auroc(y, sb):.3f}  B − A {diff[0]:+.3f} [{diff[1]:+.3f}, {diff[2]:+.3f}]")
    ra, rb = np.mean([r[1] for r in rows]), np.mean([r[2] for r in rows])
    print(f"  三年平均:A {ra:.3f}  B {rb:.3f}")

    full = make_labels(px, MAIN, at=ev, include_holdout=True).merge(feats, on=["code", "date"], how="left")
    tr, te = final_split(full)
    train, test = full[tr], full[te]
    train_a = train[train["date"] >= CUT]
    y, d = test["y"].astype(int).to_numpy(), test["date"].to_numpy()
    sa = Ensemble(lightgbm, COLS).fit(train_a).score(test)
    sb = Ensemble(lightgbm, COLS).fit(train).score(test)
    print("\n## 最終測試:同一批測試事件(測試期已經看過,只是拆開看)")
    for label, m in (("2024–2026(到 2026-10-15)", np.ones(len(y), bool)),
                     ("只看到 2026-08-25(舊資料包的測試範圍)", d <= np.datetime64("2026-08-25")),
                     ("2024", pd.to_datetime(d).year == 2024), ("2025", pd.to_datetime(d).year == 2025),
                     ("2026", pd.to_datetime(d).year == 2026)):
        diff = day_bootstrap_diff(y[m], sa[m], sb[m], d[m])
        print(f"  {label}:{int(m.sum()):,} 個;AUROC A {auroc(y[m], sa[m]):.3f}  B {auroc(y[m], sb[m]):.3f}  "
              f"B − A {diff[0]:+.3f} [{diff[1]:+.3f}, {diff[2]:+.3f}];前 20% B {y[m][sb[m] >= np.quantile(sb[m], 0.8)].mean():.1%}")

    print("\n## 測試期跌幅規則(不用特徵)的 PR-AUC,和全部猜反轉的 PR-AUC(= 反轉比例)")
    yr = pd.to_datetime(pd.Series(d)).dt.year.astype(str).to_numpy()
    idx = np.flatnonzero(te)
    folds = []
    for g in ("2024", "2025", "2026", "2024–2026"):
        m = np.ones(len(yr), bool) if g == "2024–2026" else yr == g
        sub = np.zeros(len(te), bool)
        sub[idx[m]] = True
        folds.append((g, tr, sub))
    base = feature_free_baselines(ev, full, folds=folds)
    print(base[base["baseline"].isin(["first_drop", "majority"])][["fold", "baseline", "n", "auroc", "pr_auc", "base_rate"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
