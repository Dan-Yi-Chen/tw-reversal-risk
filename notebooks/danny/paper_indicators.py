"""SOTA 論文的指標(一目均衡表、Stochastic RSI、CMF、120 / 240 天 EMA)加進來有沒有用?(只用開發期 2016–2023)

    pip install -e ".[models]"
    python notebooks/danny/paper_indicators.py

🔴 測試期 2024–2026 只拿來評估,這裡只用開發期(walk_forward,驗證 2021、2022、2023)。

1. 單獨看:每個新指標的 AUROC(方向用訓練年決定)
2. 加進模型:凍結的 LightGBM(技術指標 56 + 融資融券 10)vs 再加新指標 9 個,同一批事件、整天重抽比較
3. SOTA 標籤(三類)也比一次:三類平均 AUROC,和「有碰到線的事件裡,先跌 vs 先漲」
"""
from __future__ import annotations

import numpy as np

from margin_and_mars import MARGIN, TECH, Ensemble, day_bootstrap_diff, lightgbm
from twdata import load_prices
from twrisk.evaluate import auroc, macro_auroc
from twrisk.features import PAPER_FEATURES, margin_features, paper_features, technical_features
from twrisk.labels import KANG_KIM, MAIN, find_events, make_labels
from twrisk.splits import walk_forward

BASE = TECH + MARGIN
NEW = list(PAPER_FEATURES)


def proba3(cols, train, test):
    e = Ensemble(lightgbm, cols)
    ms = [e.make(s).fit(train[cols], train["y"].astype(int)) for s in e.seeds]
    assert list(ms[0].classes_) == [0, 1, 2]
    return np.mean([m.predict_proba(test[cols]) for m in ms], axis=0)


def main():
    px = load_prices(adjust=True, with_margin=True)
    ev = find_events(px)
    feats = (technical_features(px).merge(margin_features(px), on=["code", "date"], how="left")
             .merge(paper_features(px), on=["code", "date"], how="left"))
    data = make_labels(px, MAIN, at=ev).merge(feats, on=["code", "date"], how="left")
    folds = {name[-4:]: (data[tr], data[va]) for name, tr, va in walk_forward(data)}
    dev = data[data["y"].notna()]
    print(f"開發期事件 {len(dev):,} 個;新指標有值的比例:"
          + "、".join(f"{c} {dev[c].notna().mean():.0%}" for c in NEW))

    print("\n## 1. 單獨看的 AUROC(方向用訓練年決定)")
    for c in NEW:
        res = []
        for yr, (tr, va) in folds.items():
            t, v = tr[tr[c].notna()], va[va[c].notna()]
            sign = 1.0 if auroc(t["y"].astype(int), t[c]) >= 0.5 else -1.0
            res.append((yr, auroc(v["y"].astype(int), sign * v[c]), "+" if sign > 0 else "−"))
        print(f"  {c:16s} " + "  ".join(f"{yr}: {a:.3f}({s})" for yr, a, s in res) +
              f"  平均 {np.mean([a for _, a, _ in res]):.3f}")

    print(f"\n## 2. 主標籤:LightGBM {len(BASE)} 個 → + 新指標 {len(NEW)} 個(AUROC,差距附整天重抽區間)")
    base_auc, new_auc = [], []
    for yr, (tr, va) in folds.items():
        y, dates = va["y"].astype(int).to_numpy(), va["date"].to_numpy()
        a = Ensemble(lightgbm, BASE).fit(tr).score(va)
        b = Ensemble(lightgbm, BASE + NEW).fit(tr).score(va)
        d, lo, hi = day_bootstrap_diff(y, a, b, dates, n_boot=500)
        base_auc.append(auroc(y, a))
        new_auc.append(auroc(y, b))
        print(f"  {yr}: {base_auc[-1]:.3f} → {new_auc[-1]:.3f}  ({d:+.3f} [{lo:+.3f}, {hi:+.3f}])")
    print(f"  平均:{np.mean(base_auc):.3f} → {np.mean(new_auc):.3f}")

    print(f"\n## 3. SOTA 標籤:LightGBM {len(BASE)} 個 → + 新指標 {len(NEW)} 個")
    lab_k = make_labels(px, KANG_KIM, at=ev).merge(feats, on=["code", "date"], how="left")
    for name, tr, va in walk_forward(lab_k):
        train, test = lab_k[tr], lab_k[va]
        y = test["y"].astype(int).to_numpy()
        hit = y != 2
        line = []
        for cols in (BASE, BASE + NEW):
            p = proba3(cols, train, test)
            line.append((macro_auroc(y, p), auroc((y[hit] == 1).astype(int), p[hit, 1] / (p[hit, 0] + p[hit, 1]))))
        print(f"  {name[-4:]}: 三類平均 {line[0][0]:.3f} → {line[1][0]:.3f}   先跌 vs 先漲 {line[0][1]:.3f} → {line[1][1]:.3f}")


if __name__ == "__main__":
    main()
