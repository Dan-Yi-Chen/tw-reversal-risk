"""K 線型態(陰陽線、前一根 K 棒、頭部型態)加進來有沒有用?(只用開發期 2016–2023)

    pip install -e ".[models]"
    python notebooks/danny/candle_patterns.py

🔴 測試期 2024–2026 只拿來評估,這裡只用開發期(walk_forward,驗證 2021、2022、2023)。

1. 陰陽線與反轉:開發期事件依當天、前一天(高點那天)是紅 K / 黑 K / 收盤 = 開盤分組,看反轉比例;
   每個型態出現幾次、出現時反轉比例多少
2. 單獨看:每個新特徵的 AUROC(方向用訓練年決定)
3. 加進模型:凍結的 LightGBM(技術指標 56 + 融資融券 10)vs 再加 K 線型態 15 個,同一批事件、整天重抽比較。
   對照組:同樣多 15 欄,但每一欄在事件之間打亂 —— 看「多 15 欄」本身會讓 AUROC 動多少
4. 事後補看(1~3 跑完才加的,不在凍結規格裡,只描述):高點那天是一字線的事件,和每一輪訓練段裡每個型態有幾個
"""
from __future__ import annotations

import numpy as np
import pandas as pd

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
    ev = find_events(px)
    data = make_labels(px, MAIN, at=ev).merge(feats, on=["code", "date"], how="left")
    folds = {name[-4:]: (data[tr], data[va]) for name, tr, va in walk_forward(data)}
    dev = data[data["y"].notna()]
    year = dev["date"].dt.year
    years = sorted(year.unique())                     # 資料從哪一年開始就從哪一年算
    span = f"{years[0]}–{years[-1]}"
    print(f"開發期事件 {len(dev):,} 個,反轉 {dev['y'].mean():.1%};K 線型態最多 {dev[NEW].isna().mean().max():.2%} 是空值")

    print(f"\n## 1. 陰陽線與反轉({span} 合計)")
    for label, body in (("當天(第一根收跌)", dev["k_body"]), ("前一天(高點那天)", dev["cdl_body_prev"])):
        grp = dev.groupby(color(body))["y"].agg(["size", "mean"]).reindex(["紅 K", "黑 K", "收盤 = 開盤"])
        print(f"  {label}:" + "  ".join(f"{k} {r['size'] / len(dev):.0%}(反轉 {r['mean']:.1%})"
                                         for k, r in grp.iterrows()))
    print(f"\n  型態              出現      出現時反轉  沒出現時反轉  每年的差距({years[0]} … {years[-1]},百分點)")
    for c in PATTERNS:
        on = dev[c] == 1
        gaps = [100 * (dev.loc[on & (year == y), "y"].mean() - dev.loc[~on & (year == y), "y"].mean())
                for y in years]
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

    print("\n## 4. 事後補看(不在凍結規格裡,只描述):高點那天是一字線(高 = 低)")
    flat = (dev[["cdl_body_prev", "cdl_upper_prev", "cdl_lower_prev"]] == 0).all(axis=1)
    print(f"  {flat.sum()} 個({flat.mean():.1%}),反轉 {dev.loc[flat, 'y'].mean():.1%};"
          f"單獨當分數的 AUROC {auroc(dev['y'].astype(int), flat.astype(float)):.3f}")
    print("  逐年反轉(一字線 / 全部):" + "  ".join(
        f"{y} {dev.loc[flat & (year == y), 'y'].mean():.1%} / {dev.loc[year == y, 'y'].mean():.1%}"
        for y in years))
    raw = px.loc[px["adj_close"].notna(), ["code", "date", "close"]].sort_values(["code", "date"])
    raw["ret_raw"] = raw["close"] / raw.groupby("code")["close"].shift(1) - 1       # 漲停是用未還原價算的
    peak = (dev[["code", "date"]].merge(ev[["code", "date", "peak_date"]], on=["code", "date"], how="left")
            .merge(raw.rename(columns={"date": "peak_date"}), on=["code", "peak_date"], how="left"))
    limit_up = pd.Series(peak["ret_raw"].to_numpy() >= 0.094, index=dev.index)
    margin_ok = dev["m_eligible"].eq(1)
    print(f"  一字線裡鎖漲停(高點那天漲 ≥ 9.4%)的 {limit_up[flat].mean():.0%};"
          f"可以融資的 {margin_ok[flat].mean():.0%}(全部事件 {margin_ok.mean():.0%})")
    print(f"  只看可以融資的:一字線反轉 {dev.loc[flat & margin_ok, 'y'].mean():.1%},"
          f"全部 {dev.loc[margin_ok, 'y'].mean():.1%}")
    print("  每一輪訓練段裡每個型態有幾個(LightGBM 的凍結設定每片葉子至少 200 筆):")
    for yr, (tr, _) in folds.items():
        print(f"    驗證 {yr}:訓練 {len(tr):,} 個,"
              + "、".join(f"{CANDLE_FEATURES[c][0]} {int(tr[c].sum())}" for c in PATTERNS))


if __name__ == "__main__":
    main()
