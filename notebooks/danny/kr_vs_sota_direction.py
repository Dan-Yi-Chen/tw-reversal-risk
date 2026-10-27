"""kr_vs_sota.py 跑完之後:分數是怎麼來的?(讀 kr_vs_sota.py 存下的測試期機率,不重新訓練)

1. 只看有碰到線的樣本:先跌 vs 先漲的 AUROC(分數 = 停損機率 / (停損 + 停利機率))—— 這才是「猜方向」
2. 時間到 vs 有碰到線的 AUROC —— 這部分主要是在猜「會不會動」
3. 測試期逐年(2022 Q4、2023、2024)的 weighted AUC
"""
from __future__ import annotations

import time

import numpy as np

import kr_vs_sota as R
from krdata import load_kr_prices
from twrisk.evaluate import auroc, bootstrap_ci


def main():
    px = load_kr_prices(start="2000-01-01", end="2025-03-31")
    feats = R.features(px, R.OUT / "_cache_features.parquet")
    for li, (lname, rule) in enumerate(R.LABELS.items()):
        lab = R.sample(px, rule)
        te = ((lab["date"] > R.VAL_END) & (lab["date"] <= R.TEST_END)).to_numpy()
        y = lab.loc[te, "y"].astype(int).to_numpy()
        dates = lab.loc[te, "date"].to_numpy()
        yr = lab.loc[te, "date"].dt.year.to_numpy()
        atr = lab.loc[te, ["code", "date"]].merge(feats[["code", "date", "atr_14"]], on=["code", "date"],
                                                  how="left")["atr_14"].to_numpy(float)
        print(f"\n=== {lname}:測試期 {te.sum():,} 筆")
        hit = y != 2
        print(f"  有碰到線 {hit.mean():.1%};其中先跌 {np.mean(y[hit] == 1):.1%}")
        a = auroc((y[hit] == 1).astype(int), np.nan_to_num(atr[hit], nan=np.nanmedian(atr)))
        print(f"  只用 atr_14:先跌 vs 先漲 {max(a, 1 - a):.4f}(方向取比較好的那邊)  "
              f"時間到 vs 有碰到線 {1 - auroc((y == 2).astype(int), np.nan_to_num(atr, nan=np.nanmedian(atr))):.4f}"
              "(atr 越小越像時間到)")
        for ai, aname in enumerate(R.ARMS):
            p = np.load(R.OUT / f"_proba_{li}_{ai}_test.npy").astype(float)
            assert len(p) == len(y)
            s_dir = p[hit, 1] / (p[hit, 0] + p[hit, 1])
            lo, hi = bootstrap_ci((y[hit] == 1).astype(int), s_dir, dates[hit], 200, 0)
            print(f"  {aname}")
            print(f"    先跌 vs 先漲(猜方向) AUROC {auroc((y[hit] == 1).astype(int), s_dir):.4f} [{lo:.4f}, {hi:.4f}]")
            print(f"    時間到 vs 有碰到線(猜會不會動) AUROC {auroc((y == 2).astype(int), p[:, 2]):.4f}")
            per_year = []
            for g in sorted(set(yr)):
                m = yr == g
                share = np.bincount(y[m], minlength=3) / m.sum()
                per = [auroc((y[m] == k).astype(int), p[m, k]) for k in range(3)]
                per_year.append(f"{g} 年 {np.dot(share, per):.4f}")
            print("    weighted AUC 逐年:" + "、".join(per_year))
    print(time.strftime("%H:%M:%S"), "完成")


if __name__ == "__main__":
    main()
