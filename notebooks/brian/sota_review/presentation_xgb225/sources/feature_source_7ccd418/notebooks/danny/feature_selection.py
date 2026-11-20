"""LightGBM + 特徵篩選(只用開發期 2016–2023;2024 年以後沒有看)。

    pip install -e ".[models]"                 # 第一次:裝 scikit-learn 和 lightgbm
    python notebooks/danny/feature_selection.py

選特徵只看 2021、2022 兩年,2023 年留著當確認,避免「用同一批資料選特徵又拿來報成績」:

1. 全部特徵:LightGBM、邏輯迴歸在三輪驗證(2021、2022、2023)的 AUROC
2. 重要性:在 2021、2022 兩輪的驗證年做排列重要性(打亂一個欄位,AUROC 掉多少)
3. 去重複:2023 年以前(2016–2022)的事件上 |Spearman 相關| > 0.85 的分成一群,每群留重要性最高的一個
4. 只用每群代表重算排列重要性,兩年都 > 0 的留下 = 選出來的特徵
5. 2023 年確認:選出來的 vs 全部 vs 同樣個數隨機挑(5 次) vs 原本 22 個日 K 指標
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from twdata import load_prices
from twrisk.evaluate import auroc
from twrisk.features import FEATURES, technical_features
from twrisk.labels import MAIN, find_events, make_labels
from twrisk.splits import walk_forward

SEEDS = (0, 1, 2)
ORIGINAL_22 = list(FEATURES)[:22]


def lightgbm(seed):
    return LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                          random_state=seed, verbose=-1)


def logistic(seed=0):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))


class Ensemble:
    """同一個模型換 3 個亂數種子,機率取平均(讓結果不要因為種子跳來跳去)。"""

    def __init__(self, make, cols):
        self.make, self.cols = make, list(cols)

    def fit(self, df):
        y = df["y"].astype(int)
        self.models = [self.make(s).fit(df[self.cols], y) for s in SEEDS]
        return self

    def score(self, df):
        return np.mean([m.predict_proba(df[self.cols])[:, 1] for m in self.models], axis=0)


def day_bootstrap_diff(y, s_a, s_b, dates, n_boot=1000, seed=0):
    """AUROC(b) − AUROC(a),同一批事件、整天整天重抽。"""
    rng = np.random.default_rng(seed)
    days = pd.factorize(pd.Series(dates))[0]
    groups = [np.flatnonzero(days == k) for k in range(days.max() + 1)]
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        diffs.append(auroc(y[idx], s_b[idx]) - auroc(y[idx], s_a[idx]))
    return auroc(y, s_b) - auroc(y, s_a), *np.percentile(diffs, [2.5, 97.5])


def permutation_importance(model, df, cols, repeats=5, seed=0):
    """打亂一個欄位,驗證年的 AUROC 掉多少(掉越多越重要;≤ 0 代表沒用)。"""
    rng = np.random.default_rng(seed)
    y = df["y"].astype(int).to_numpy()
    base = auroc(y, model.score(df))
    out = {}
    for c in cols:
        drops = []
        for _ in range(repeats):
            shuffled = df.copy()
            shuffled[c] = rng.permutation(shuffled[c].to_numpy())
            drops.append(base - auroc(y, model.score(shuffled)))
        out[c] = float(np.mean(drops))
    return pd.Series(out)


def main():
    px = load_prices(adjust=True)
    data = make_labels(px, MAIN, at=find_events(px)).merge(technical_features(px), on=["code", "date"], how="left")
    folds = {name[-4:]: (data[tr], data[va]) for name, tr, va in walk_forward(data)}
    allc = list(FEATURES)
    print(f"事件 {data['y'].notna().sum():,} 個(開發期),特徵 {len(allc)} 個")

    # 1. 全部特徵
    print("\n## 1. 全部特徵,AUROC")
    for label, make, cols in (("LightGBM 全部", lightgbm, allc), ("邏輯迴歸 全部", logistic, allc),
                              ("LightGBM 原本 22 個", lightgbm, ORIGINAL_22)):
        res = {yr: auroc(va["y"].astype(int), Ensemble(make, cols).fit(tr).score(va)) for yr, (tr, va) in folds.items()}
        print(f"  {label:22s}", "  ".join(f"{yr}: {a:.3f}" for yr, a in res.items()), f"  平均 {np.mean(list(res.values())):.3f}")

    # 2. 重要性(只用 2021、2022)
    sel_years = ("2021", "2022")
    imp = pd.DataFrame({yr: permutation_importance(Ensemble(lightgbm, allc).fit(folds[yr][0]), folds[yr][1], allc)
                        for yr in sel_years})
    imp["mean"] = imp.mean(axis=1)

    # 3. 去重複
    pre = data[(data["y"].notna()) & (data["date"] < "2023-01-01")]
    rho = pre[allc].corr(method="spearman").abs().fillna(0).to_numpy()
    np.fill_diagonal(rho, 1)
    groups = fcluster(linkage(squareform(1 - rho, checks=False), "average"), t=0.15, criterion="distance")
    reps = [imp.loc[[c for c, k in zip(allc, groups) if k == g], "mean"].idxmax() for g in sorted(set(groups))]
    print(f"\n## 3. 去重複:{len(allc)} 個 → {len(reps)} 群")
    for g in sorted(set(groups)):
        members = [c for c, k in zip(allc, groups) if k == g]
        if len(members) > 1:
            print(f"  {' / '.join(members)}  → 留 {imp.loc[members, 'mean'].idxmax()}")

    # 4. 只用每群代表重算重要性,兩年都 > 0 的留下
    imp2 = pd.DataFrame({yr: permutation_importance(Ensemble(lightgbm, reps).fit(folds[yr][0]), folds[yr][1], reps)
                         for yr in sel_years})
    imp2["mean"] = imp2.mean(axis=1)
    imp2 = imp2.sort_values("mean", ascending=False)
    chosen = [c for c in imp2.index if (imp2.loc[c, list(sel_years)] > 0).all()]
    print(f"\n## 4. 排列重要性(AUROC 掉多少,×1000),兩年都 > 0 的 {len(chosen)} 個打 ✓")
    for c, r in imp2.iterrows():
        print(f"  {'✓' if c in chosen else ' '} {c:20s} {FEATURES[c][0]:10s} "
              f"2021 {1000 * r['2021']:+5.1f}  2022 {1000 * r['2022']:+5.1f}")

    # 5. 2023 確認
    tr, va = folds["2023"]
    y, dates = va["y"].astype(int).to_numpy(), va["date"].to_numpy()
    s_all = Ensemble(lightgbm, allc).fit(tr).score(va)
    print(f"\n## 5. 2023 年確認(訓練 {tr['date'].dt.year.min()}–2022)")
    print(f"  LightGBM 全部 {len(allc)} 個: {auroc(y, s_all):.3f}")
    for label, cols in ((f"選出來的 {len(chosen)} 個", chosen), (f"每群代表 {len(reps)} 個", reps),
                        ("原本 22 個", ORIGINAL_22)):
        s = Ensemble(lightgbm, cols).fit(tr).score(va)
        d, lo, hi = day_bootstrap_diff(y, s_all, s, dates)
        print(f"  LightGBM {label:14s}: {auroc(y, s):.3f}  比全部 {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    rnd = []
    for k in range(5):
        cols = list(np.random.default_rng(100 + k).choice(allc, len(chosen), replace=False))
        rnd.append(auroc(y, Ensemble(lightgbm, cols).fit(tr).score(va)))
    print(f"  LightGBM 隨機挑 {len(chosen)} 個(5 次): " + " ".join(f"{a:.3f}" for a in rnd) + f"  平均 {np.mean(rnd):.3f}")
    s = Ensemble(logistic, chosen).fit(tr).score(va)
    print(f"  邏輯迴歸 選出來的 {len(chosen)} 個: {auroc(y, s):.3f}")

    # 6. 重要性本身也要確認:選出來的特徵到了 2023 年還有沒有用
    imp23 = permutation_importance(Ensemble(lightgbm, reps).fit(tr), va, reps)
    print(f"\n## 6. 2023 年的排列重要性(×1000):選出來的 {len(chosen)} 個裡,"
          f"{int((imp23[chosen] > 0).sum())} 個在 2023 年仍 > 0")
    for c in chosen:
        print(f"  {c:20s} 2021 {1000 * imp2.loc[c, '2021']:+5.1f}  2022 {1000 * imp2.loc[c, '2022']:+5.1f}  "
              f"2023 {1000 * imp23[c]:+5.1f}")

    # 7. 整組打亂:日 K、背離、週 K 各自有多少貢獻
    groups = {"日 K": [c for c in allc if not c.startswith("w_") and FEATURES[c][0] != "背離"
                       and not FEATURES[c][0].startswith("背離")],
              "背離": [c for c in allc if FEATURES[c][0].startswith("背離")],
              "週 K": [c for c in allc if c.startswith("w_")]}
    print("\n## 7. 整組打亂(同一列的整組欄位一起換),AUROC 掉多少(×1000),每組打亂 5 次取平均")
    for yr, (tr_, va_) in folds.items():
        model = Ensemble(lightgbm, allc).fit(tr_)
        yv = va_["y"].astype(int).to_numpy()
        base = auroc(yv, model.score(va_))
        rng = np.random.default_rng(0)
        line = []
        for gname, cols in groups.items():
            drops = []
            for _ in range(5):
                shuffled = va_.copy()
                shuffled[cols] = shuffled[cols].to_numpy()[rng.permutation(len(shuffled))]
                drops.append(base - auroc(yv, model.score(shuffled)))
            line.append(f"{gname}({len(cols)}) {1000 * np.mean(drops):+5.1f}")
        print(f"  {yr}: " + "  ".join(line))


if __name__ == "__main__":
    main()
