"""最終測試 2024–2026:重現 docs/FINAL_TEST.md 的數字(2026-10-27 已經跑過一次,測試期已經看過)。

    pip install -e ".[models]"
    python notebooks/danny/final_test.py

模型、特徵、切法都照凍結規格(見 docs/FINAL_TEST.md),不調參:
twrisk.splits.final_split,2024 年以前訓練一次、2024 年以後測試。
🔴 這支只是重現已經公布的結果。改了特徵或模型再跑,數字要註明「測試期已經看過」,不能當成沒看過的成績。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from margin_and_mars import MARGIN, TECH, Ensemble, day_bootstrap_diff, lightgbm, logistic
from twdata import load_prices
from twrisk.evaluate import auroc, average_precision, bootstrap_ci, feature_free_baselines, macro_auroc
from twrisk.features import margin_features, technical_features
from twrisk.labels import KANG_KIM, MAIN, find_events, make_labels
from twrisk.splits import final_split

MODELS = [("邏輯迴歸", logistic, TECH + MARGIN), ("LightGBM 只有技術指標", lightgbm, TECH),
          ("LightGBM 技術指標 + 融資融券", lightgbm, TECH + MARGIN)]
GROUPS = ["2024", "2025", "2026", "2024–2026"]


def group_masks(dates):
    yr = pd.to_datetime(pd.Series(dates)).dt.year.astype(str).to_numpy()
    return {g: np.ones(len(yr), bool) if g == "2024–2026" else yr == g for g in GROUPS}


def baseline_folds(tr, te, masks):
    """feature_free_baselines 吃 (名稱, 訓練 mask, 測試 mask);測試 mask 依年份切開。"""
    idx = np.flatnonzero(te)
    out = []
    for g, m in masks.items():
        sub = np.zeros(len(te), bool)
        sub[idx[m]] = True
        out.append((g, tr, sub))
    return out


def main():
    assert len(TECH) == 56 and len(MARGIN) == 10
    px = load_prices(adjust=True, with_margin=True)
    ev = find_events(px)
    feats = technical_features(px).merge(margin_features(px), on=["code", "date"], how="left")

    # ------------------------------------------------------------ 主標籤
    data = make_labels(px, MAIN, at=ev, include_holdout=True).merge(feats, on=["code", "date"], how="left")
    tr, te = final_split(data)
    train, test = data[tr], data[te]
    y_all, dates_all = test["y"].astype(int).to_numpy(), test["date"].to_numpy()
    masks = group_masks(dates_all)
    major = int(train["y"].astype(int).mode().iloc[0])
    print(f"訓練 {tr.sum():,} 個事件(到 {train['date'].max().date()}),反轉 {train['y'].mean():.1%},多數類 = {major}")
    print(f"測試 {te.sum():,} 個事件(到 {test['date'].max().date()}):"
          + "、".join(f"{g} 年 {m.sum():,}" for g, m in masks.items() if g != "2024–2026"))

    base = feature_free_baselines(ev, data, folds=baseline_folds(tr, te, masks)).set_index(["fold", "baseline"])
    scores = {name: Ensemble(make, cols).fit(train).score(test) for name, make, cols in MODELS}

    print("\n## 主標籤(反轉 vs 延續);正確率以下用 0.5 當門檻,前 20% = 分數最高的 1/5 事件實際反轉比例")
    for g, m in masks.items():
        y = y_all[m]
        pred = np.full(len(y), major)
        print(f"\n[{g}] {m.sum():,} 個事件,反轉 {y.mean():.1%}")
        print(f"  {'猜多數類(= 全部猜反轉)':28s} AUROC 0.500                 正確率 {accuracy_score(y, pred):.1%}  F1 {f1_score(y, pred):.3f}")
        r = base.loc[(g, "first_drop")]
        print(f"  {'跌幅規則(不用特徵)':28s} AUROC {r['auroc']:.3f} [{r['auroc_lo']:.3f}, {r['auroc_hi']:.3f}]")
        for name, _, _ in MODELS:
            s = scores[name][m]
            lo, hi = bootstrap_ci(y, s, dates_all[m], 1000, 0)
            p = (s >= 0.5).astype(int)
            top = s >= np.quantile(s, 0.8)
            print(f"  {name:28s} AUROC {auroc(y, s):.3f} [{lo:.3f}, {hi:.3f}]  PR-AUC {average_precision(y, s):.3f}  "
                  f"正確率 {accuracy_score(y, p):.1%}  精確率 {precision_score(y, p):.1%}  召回率 {recall_score(y, p):.1%}  "
                  f"F1 {f1_score(y, p):.3f}  前 20% {y[top].mean():.1%}")

    print("\n## 補充:同一批事件、整天重抽 1000 次的 AUROC 差距")
    drop = data[["code", "date"]].merge(ev[["code", "date", "first_drop"]], on=["code", "date"], how="left")["first_drop"].to_numpy()
    sign = 1.0 if auroc(train["y"].astype(int), drop[tr]) >= 0.5 else -1.0     # 方向用訓練期決定,同 feature_free_baselines
    s_rule, s_all, s_tech = sign * drop[te], scores[MODELS[2][0]], scores[MODELS[1][0]]
    assert abs(auroc(y_all, s_rule) - base.loc[("2024–2026", "first_drop"), "auroc"]) < 1e-12
    for g, m in masks.items():
        a = day_bootstrap_diff(y_all[m], s_rule[m], s_all[m], dates_all[m])
        b = day_bootstrap_diff(y_all[m], s_tech[m], s_all[m], dates_all[m])
        print(f"  {g:9s} LightGBM(全部) − 跌幅規則 {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}]   "
              f"加融資融券 {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}]")

    # ------------------------------------------------------------ SOTA 標籤(三類)
    data_k = make_labels(px, KANG_KIM, at=ev, include_holdout=True).merge(feats, on=["code", "date"], how="left")
    trk, tek = final_split(data_k)
    train_k, test_k = data_k[trk], data_k[tek]
    yk_all = test_k["y"].astype(int).to_numpy()
    masks_k = group_masks(test_k["date"].to_numpy())
    major_k = int(train_k["y"].astype(int).mode().iloc[0])
    base_k = feature_free_baselines(ev, data_k, folds=baseline_folds(trk, tek, masks_k)).set_index(["fold", "baseline"])
    probs = {}
    for name, make, cols in MODELS:
        e = Ensemble(make, cols)
        ms = [e.make(sd).fit(train_k[cols], train_k["y"].astype(int)) for sd in e.seeds]
        probs[name] = np.mean([mm.predict_proba(test_k[cols]) for mm in ms], axis=0)
        assert list(ms[0].classes_) == [0, 1, 2]

    print("\n## SOTA 標籤(先漲 9% / 先跌 9% / 29 天時間到);AUROC 與 F1 是三類各自算再平均")
    for g, m in masks_k.items():
        y = yk_all[m]
        print(f"\n[{g}] {m.sum():,} 個事件")
        print(f"  {'猜多數類':28s} AUROC 0.500  正確率 {(y == major_k).mean():.1%}  "
              f"F1 {f1_score(y, np.full(len(y), major_k), average='macro'):.3f}")
        print(f"  {'漲幅規則(不用特徵)':28s} AUROC {base_k.loc[(g, 'rise_5d'), 'auroc']:.3f}")
        for name, _, _ in MODELS:
            p = probs[name][m]
            print(f"  {name:28s} AUROC {macro_auroc(y, p):.3f}  正確率 {accuracy_score(y, p.argmax(1)):.1%}  "
                  f"F1 {f1_score(y, p.argmax(1), average='macro'):.3f}")


if __name__ == "__main__":
    main()
