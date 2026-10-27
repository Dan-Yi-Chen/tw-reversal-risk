"""為什麼 SOTA 標籤(KANG_KIM,三類)的 AUROC 比主標籤高?把三類平均 AUROC 拆成每一類來看。

    pip install -e ".[models]"
    python notebooks/danny/sota_label_breakdown.py

模型是凍結的 LightGBM(技術指標 56 個 + 融資融券 10 個,3 個種子平均),不調參。
開發期 = walk_forward(驗證 2021、2022、2023);測試期 = final_split,只是把已經公布的分數拆開看(測試期已經看過)。

1. 每一類各自的 AUROC(one-vs-rest)、F1,模型猜每一類的比例
2. 只看有碰到線的事件:先跌 vs 先漲分不分得出來(這才是跟主標籤一樣的方向題)
3. 只用一個波動度特徵,分辨「時間到」那一類;同樣的特徵拿去猜主標籤
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from margin_and_mars import MARGIN, TECH, lightgbm
from twdata import load_prices
from twrisk.evaluate import auroc, macro_auroc
from twrisk.features import margin_features, technical_features
from twrisk.labels import KANG_KIM, MAIN, find_events, make_labels
from twrisk.splits import final_split, walk_forward

COLS = TECH + MARGIN
CLASSES = {0: "先漲(停利)", 1: "先跌(停損)", 2: "時間到"}
VOL = ["atr_14", "volatility_20", "bb_width"]


def fit_predict(train, test):
    ms = [lightgbm(s).fit(train[COLS], train["y"].astype(int)) for s in (0, 1, 2)]
    assert list(ms[0].classes_) == [0, 1, 2]
    return np.mean([m.predict_proba(test[COLS]) for m in ms], axis=0)


def one_feature(train, test, col, cls):
    """只用一個特徵分辨某一類;方向用訓練期決定,空值補訓練期中位數。"""
    med = train[col].median()
    a = auroc((train["y"] == cls).astype(int), train[col].fillna(med))
    return auroc((test["y"] == cls).astype(int), (1 if a >= 0.5 else -1) * test[col].fillna(med))


def breakdown(name, train, test):
    y = test["y"].astype(int).to_numpy()
    p = fit_predict(train, test)
    f1 = f1_score(y, p.argmax(1), average=None, labels=[0, 1, 2])
    print(f"\n[{name}] {len(y):,} 個事件,三類平均 AUROC {macro_auroc(y, p):.3f},三類平均 F1 {f1.mean():.3f}")
    for k, label in CLASSES.items():
        print(f"  {label:8s} 占 {np.mean(y == k):5.1%}  AUROC {auroc((y == k).astype(int), p[:, k]):.3f}  "
              f"F1 {f1[k]:.3f}  模型猜這一類 {np.mean(p.argmax(1) == k):5.1%}")
    hit = y != 2
    print(f"  有碰到線的事件裡,先跌 vs 先漲:AUROC {auroc((y[hit] == 1).astype(int), p[hit, 1] / (p[hit, 0] + p[hit, 1])):.3f}")
    print("  只用一個特徵分辨「時間到」:" + "  ".join(f"{c} {one_feature(train, test, c, 2):.3f}" for c in VOL))


def main():
    px = load_prices(adjust=True, with_margin=True)
    ev = find_events(px)
    feats = technical_features(px).merge(margin_features(px), on=["code", "date"], how="left")

    print("## SOTA 標籤,開發期")
    lab = make_labels(px, KANG_KIM, at=ev).merge(feats, on=["code", "date"], how="left")
    for name, tr, va in walk_forward(lab):
        breakdown(name, lab[tr], lab[va])

    print("\n## SOTA 標籤,測試期 2024–2026(凍結模型的分數拆開看,不拿來改模型)")
    lab_t = make_labels(px, KANG_KIM, at=ev, include_holdout=True).merge(feats, on=["code", "date"], how="left")
    tr, te = final_split(lab_t)
    breakdown("test 2024–2026", lab_t[tr], lab_t[te])

    print("\n## 對照:同樣的波動度特徵拿去猜主標籤(反轉),開發期")
    lab_m = make_labels(px, MAIN, at=ev).merge(feats, on=["code", "date"], how="left")
    for name, tr, va in walk_forward(lab_m):
        print(f"  {name}  " + "  ".join(f"{c} {one_feature(lab_m[tr], lab_m[va], c, 1):.3f}" for c in VOL))


if __name__ == "__main__":
    main()
