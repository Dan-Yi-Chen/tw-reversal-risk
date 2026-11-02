"""K 線型態(陰陽線、前一根 K 棒、頭部型態)加進來有沒有用?(只用開發期 2019–2023)

    pip install -e ".[models]"
    python notebooks/danny/candle_patterns.py

🔴 測試期 2024–2026 已經看過了,這裡只用開發期(walk_forward,驗證 2021、2022、2023)。

1. 陰陽線與反轉:開發期事件依當天、前一天(高點那天)是紅 K / 黑 K / 收盤 = 開盤分組,看反轉比例;
   每個型態出現幾次、出現時反轉比例多少
2. 單獨看:每個新特徵的 AUROC(方向用訓練年決定)
3. 加進模型:凍結的 LightGBM(技術指標 56 + 融資融券 10)vs 再加 K 線型態 15 個,同一批事件、整天重抽比較。
   對照組:同樣多 15 欄,但每一欄在事件之間打亂 —— 看「多 15 欄」本身會讓 AUROC 動多少
"""
from __future__ import annotations

import numpy as np

from margin_and_mars import MARGIN, TECH, Ensemble, day_bootstrap_diff, lightgbm
from twdata import load_prices
from twrisk.evaluate import auroc
from twrisk.features import CANDLE_FEATURES, candle_features, margin_features, technical_features
from twrisk.labels import MAIN, find_events, make_labels
from twrisk.splits import walk_forward

BASE = TECH + MARGIN
NEW = list(CANDLE_FEATURES)
PATTERNS = [c for c in NEW if CANDLE_FEATURES[c][0] not in ("前一根 K 棒", "陰陽線")]


def color(body):
    return np.select([body > 0, body < 0], ["紅 K", "黑 K"], "收盤 = 開盤")


def shuffled(df, seed):
    """對照組:K 線型態 15 欄各自在事件之間打亂 —— 每一欄的分布不變,跟標籤的關係沒了。"""
    out, rng = df.copy(), np.random.default_rng(seed)
    for c in NEW:
        out[c] = out[c].to_numpy()[rng.permutation(len(out))]
    return out


def main():
    assert len(BASE) == 66 and len(NEW) == 15
    px = load_prices(adjust=True, with_margin=True)
    feats = (technical_features(px).merge(margin_features(px), on=["code", "date"], how="left")
             .merge(candle_features(px), on=["code", "date"], how="left"))
    data = make_labels(px, MAIN, at=find_events(px)).merge(feats, on=["code", "date"], how="left")
    folds = {name[-4:]: (data[tr], data[va]) for name, tr, va in walk_forward(data)}
    dev = data[data["y"].notna()]
    year = dev["date"].dt.year
    print(f"開發期事件 {len(dev):,} 個,反轉 {dev['y'].mean():.1%};K 線型態最多 {dev[NEW].isna().mean().max():.2%} 是空值")

    print("\n## 1. 陰陽線與反轉(2019–2023 合計)")
    for label, body in (("當天(第一根收跌)", dev["k_body"]), ("前一天(高點那天)", dev["cdl_body_prev"])):
        grp = dev.groupby(color(body))["y"].agg(["size", "mean"]).reindex(["紅 K", "黑 K", "收盤 = 開盤"])
        print(f"  {label}:" + "  ".join(f"{k} {r['size'] / len(dev):.0%}(反轉 {r['mean']:.1%})"
                                         for k, r in grp.iterrows()))
    print("\n  型態              出現      出現時反轉  沒出現時反轉  每年的差距(2019 … 2023,百分點)")
    for c in PATTERNS:
        on = dev[c] == 1
        gaps = [100 * (dev.loc[on & (year == y), "y"].mean() - dev.loc[~on & (year == y), "y"].mean())
                for y in range(2019, 2024)]
        print(f"  {CANDLE_FEATURES[c][0]:6s} {on.sum():5,} 個({on.mean():5.1%})   {dev.loc[on, 'y'].mean():.1%}"
              f"       {dev.loc[~on, 'y'].mean():.1%}     " + " ".join(f"{g:+5.1f}" for g in gaps))

    print("\n## 2. 單獨看的 AUROC(方向用訓練年決定)")
    for c in NEW:
        res = []
        for yr, (tr, va) in folds.items():
            t, v = tr[tr[c].notna()], va[va[c].notna()]
            sign = 1.0 if auroc(t["y"].astype(int), t[c]) >= 0.5 else -1.0
            res.append((yr, auroc(v["y"].astype(int), sign * v[c]), "+" if sign > 0 else "−"))
        print(f"  {c:24s} " + "  ".join(f"{yr}: {a:.3f}({s})" for yr, a, s in res) +
              f"  平均 {np.mean([a for _, a, _ in res]):.3f}")

    print(f"\n## 3. 加進模型:LightGBM {len(BASE)} 個 → + K 線型態 {len(NEW)} 個(AUROC,差距附整天重抽 95% 區間)")
    diffs, placebo = [], []
    for yr, (tr, va) in folds.items():
        y, dates = va["y"].astype(int).to_numpy(), va["date"].to_numpy()
        a = Ensemble(lightgbm, BASE).fit(tr).score(va)
        b = Ensemble(lightgbm, BASE + NEW).fit(tr).score(va)
        p = Ensemble(lightgbm, BASE + NEW).fit(shuffled(tr, 0)).score(shuffled(va, 1))
        diffs.append(day_bootstrap_diff(y, a, b, dates, n_boot=500))
        placebo.append(day_bootstrap_diff(y, a, p, dates, n_boot=500))
        (d, lo, hi), (dp, plo, phi) = diffs[-1], placebo[-1]
        print(f"  {yr}: {auroc(y, a):.3f} → {auroc(y, b):.3f}  ({d:+.3f} [{lo:+.3f}, {hi:+.3f}])"
              f"   對照組(打亂){auroc(y, p):.3f}  ({dp:+.3f} [{plo:+.3f}, {phi:+.3f}])")
    mean_d, mean_p = np.mean([d[0] for d in diffs]), np.mean([p[0] for p in placebo])
    print(f"  三年平均差距:加 K 線型態 {mean_d:+.3f},對照組 {mean_p:+.3f}")

    checks = [("三年的差距都 > 0", all(d[0] > 0 for d in diffs)),
              ("至少兩年的區間整個在 0 以上", sum(d[1] > 0 for d in diffs) >= 2),
              ("三年平均差距 > 對照組", mean_d > mean_p)]
    print("\n## 判讀(先講好的規則:三條都過才算有幫助)")
    for name, ok in checks:
        print(f"  {'✅' if ok else '❌'} {name}")
    print(f"  → {'有幫助' if all(ok for _, ok in checks) else '沒有幫助'}(不論結果,最終測試凍結的 66 個不改、測試期不跑)")


if __name__ == "__main__":
    main()
