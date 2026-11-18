"""融資融券特徵有沒有用?MARS 式的分段直線模型跟邏輯迴歸、LightGBM 比起來如何?(只用開發期 2016–2023)

    pip install -e ".[models]"
    python notebooks/danny/margin_and_mars.py

1. 融資融券跟反轉:開發期事件依各特徵分 5 等分,看反轉比例
2. 單獨看:每個融資融券特徵的 AUROC(方向用訓練年決定)
3. 加進模型:技術指標去重複後的 56 個 vs 56 + 融資融券 10 個,同一批事件、整天重抽比較
4. 整組打亂融資融券 10 個,AUROC 掉多少
5. MARS 式模型:每個特徵切成幾段直線(分段點放在分位數),再做邏輯迴歸
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from twdata import load_prices
from twrisk.evaluate import auroc
from twrisk.features import FEATURES, MARGIN_FEATURES, margin_features, technical_features
from twrisk.labels import MAIN, find_events, make_labels
from twrisk.splits import walk_forward

SEEDS = (0, 1, 2)
# 跟別的特徵高度相關、可以拿掉的 15 個(見 docs/FEATURES.md「LightGBM 與特徵篩選」)
REDUNDANT = ["cci_20", "kd_k", "high_gap_60", "ma_gap_20", "w_ma_gap_5", "w_ret_4", "ma_gap_60", "macd", "macd_signal",
             "w_ret_13", "w_ma_gap_10", "w_ma_gap_20", "w_cci_20", "w_rsi_14", "w_kd_d"]
TECH = [c for c in FEATURES if c not in REDUNDANT]
MARGIN = list(MARGIN_FEATURES)


def lightgbm(seed):
    return LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                          random_state=seed, verbose=-1)


def logistic(seed=0):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))


def mars_like(seed=0):
    """每個特徵切成 4 段直線(分段點在 20/40/60/80% 分位數),兩端拉平,再做邏輯迴歸(正則化壓掉沒用的段)。"""
    return make_pipeline(SimpleImputer(strategy="median"),
                         SplineTransformer(n_knots=6, degree=1, knots="quantile", extrapolation="constant"),
                         LogisticRegression(max_iter=5000, C=0.02))


class Ensemble:
    def __init__(self, make, cols):
        self.make, self.cols = make, list(cols)
        self.seeds = SEEDS if make is lightgbm else (0,)

    def fit(self, df):
        self.models = [self.make(s).fit(df[self.cols], df["y"].astype(int)) for s in self.seeds]
        return self

    def score(self, df):
        return np.mean([m.predict_proba(df[self.cols])[:, 1] for m in self.models], axis=0)


def day_bootstrap_diff(y, s_a, s_b, dates, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.factorize(pd.Series(dates))[0]
    groups = [np.flatnonzero(days == k) for k in range(days.max() + 1)]
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        diffs.append(auroc(y[idx], s_b[idx]) - auroc(y[idx], s_a[idx]))
    return auroc(y, s_b) - auroc(y, s_a), *np.percentile(diffs, [2.5, 97.5])


def main():
    px = load_prices(adjust=True, with_margin=True)
    data = (make_labels(px, MAIN, at=find_events(px))
            .merge(technical_features(px), on=["code", "date"], how="left")
            .merge(margin_features(px), on=["code", "date"], how="left"))
    dev = data[data["y"].notna()]
    folds = {name[-4:]: (data[tr], data[va]) for name, tr, va in walk_forward(data)}
    print(f"開發期事件 {len(dev):,} 個;有融資融券資料 {dev['m_eligible'].notna().mean():.1%},"
          f"可以融資 {dev['m_eligible'].eq(1).mean():.1%}")

    print(f"\n## 1. 反轉比例({dev['date'].dt.year.min()}–{dev['date'].dt.year.max()} 合計),依特徵分 5 等分(低 → 高)")
    print(f"  可以融資 {dev.loc[dev['m_eligible'] == 1, 'y'].mean():.3f}  不能融資 {dev.loc[dev['m_eligible'] == 0, 'y'].mean():.3f}")
    for c in MARGIN[1:]:
        q = pd.qcut(dev[c], 5, labels=False, duplicates="drop")
        rates = dev.groupby(q)["y"].mean()
        print(f"  {c:15s} " + " ".join(f"{v:.3f}" for v in rates) +
              f"   (20% / 80% 分位 {dev[c].quantile(0.2):.3g} / {dev[c].quantile(0.8):.3g})")

    print("\n## 2. 單獨看的 AUROC(方向用訓練年決定)")
    for c in MARGIN:
        res = []
        for yr, (tr, va) in folds.items():
            t, v = tr[tr[c].notna()], va[va[c].notna()]
            sign = 1.0 if auroc(t["y"].astype(int), t[c]) >= 0.5 else -1.0
            res.append((yr, auroc(v["y"].astype(int), sign * v[c]), "+" if sign > 0 else "−"))
        print(f"  {c:15s} " + "  ".join(f"{yr}: {a:.3f}({s})" for yr, a, s in res) + f"  平均 {np.mean([a for _, a, _ in res]):.3f}")

    print(f"\n## 3. 加進模型:技術指標 {len(TECH)} 個 → + 融資融券 {len(MARGIN)} 個(AUROC,差距附整天重抽區間)")
    for label, make in (("LightGBM", lightgbm), ("邏輯迴歸", logistic), ("MARS 式", mars_like)):
        line = []
        for yr, (tr, va) in folds.items():
            y, dates = va["y"].astype(int).to_numpy(), va["date"].to_numpy()
            a = Ensemble(make, TECH).fit(tr).score(va)
            b = Ensemble(make, TECH + MARGIN).fit(tr).score(va)
            d, lo, hi = day_bootstrap_diff(y, a, b, dates, n_boot=500)
            line.append(f"{yr}: {auroc(y, a):.3f} → {auroc(y, b):.3f} ({d:+.3f} [{lo:+.3f}, {hi:+.3f}])")
        print(f"  {label:8s} " + " | ".join(line))
    only = {yr: auroc(va["y"].astype(int), Ensemble(lightgbm, MARGIN).fit(tr).score(va)) for yr, (tr, va) in folds.items()}
    print("  LightGBM 只用融資融券 " + "  ".join(f"{yr}: {a:.3f}" for yr, a in only.items()))

    print("\n## 4. 整組打亂融資融券(LightGBM,技術指標 + 融資融券),AUROC 掉多少(×1000)")
    for yr, (tr, va) in folds.items():
        model = Ensemble(lightgbm, TECH + MARGIN).fit(tr)
        y = va["y"].astype(int).to_numpy()
        base, rng, drops = auroc(y, model.score(va)), np.random.default_rng(0), []
        for _ in range(5):
            shuffled = va.copy()
            shuffled[MARGIN] = shuffled[MARGIN].to_numpy()[rng.permutation(len(shuffled))]
            drops.append(base - auroc(y, model.score(shuffled)))
        print(f"  {yr}: {1000 * np.mean(drops):+.1f}")

    print(f"\n## 5. 三種模型(技術指標 {len(TECH)} 個 + 融資融券 {len(MARGIN)} 個)")
    for label, make in (("邏輯迴歸(直線)", logistic), ("MARS 式(分段直線)", mars_like), ("LightGBM(樹)", lightgbm)):
        res = {yr: auroc(va["y"].astype(int), Ensemble(make, TECH + MARGIN).fit(tr).score(va)) for yr, (tr, va) in folds.items()}
        print(f"  {label:16s} " + "  ".join(f"{yr}: {a:.3f}" for yr, a in res.items()) + f"  平均 {np.mean(list(res.values())):.3f}")


if __name__ == "__main__":
    main()
