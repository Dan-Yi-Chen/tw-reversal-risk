"""凍結模型的 SHAP 值和開發期分數:給 SHAP 圖和錯誤分析用(只用開發期 2019–2023)。

    pip install -e ".[models]"
    python notebooks/danny/shap_frozen.py          # 約 1 分鐘;輸出 data/shap_frozen/(不進 git)

模型就是最終測試凍結的那個:LightGBM,技術指標 56 + 融資融券 10,種子 0/1/2 平均(設定見 docs/FINAL_TEST.md)。
開發期 walk_forward 三輪:用驗證年之前的事件訓練,解釋驗證年(2021、2022、2023)的每一個事件。

SHAP 用 LightGBM 內建的 `predict(X, pred_contrib=True)`(TreeSHAP,不用另外裝 shap 套件)。
- 單位是 log-odds(對數勝算):正的 = 把這個事件往「反轉」推,負的 = 往「延續」推。
- 三個種子各算一次再平均。每個事件:66 個 SHAP 加起來 + shap_base = 三個種子 raw score 的平均(程式會檢查)。
- score 是三個種子「機率」的平均,跟 FINAL_TEST 的分數一樣;跟 SHAP 解釋的 log-odds 平均排序幾乎相同(會印出來)。

輸出(data/shap_frozen/):
  shap_dev.parquet      一個事件一列(2021–2023 驗證年):
                          code、date、year、y(1 = 反轉)、outcome、score(模型給的反轉機率)
                          分組欄位 margin_group(能不能融資)、rise_5d / rise_group(高點前 5 天漲幅)、
                                   mkt_ret_20 / mkt_group(大盤前 20 天漲跌)
                          66 個特徵值(欄名 = 特徵名)、66 個 SHAP 值(shap_特徵名)、shap_base
  importance.csv        每個特徵:組別、指標名稱、平均 |SHAP|(三年合計、每一年)、每一年的名次
  group_importance.csv  日 K、週 K、背離、融資融券各一列:每個事件先把組內的 SHAP 加起來,再取平均 |SHAP|

🔴 SHAP 只拿來解釋,不要因為它回頭改模型或挑特徵。測試期 2024–2026 不在這裡。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from margin_and_mars import Ensemble, lightgbm
from try_features import BASE, KEYS, build_data
from twdata import load_prices
from twrisk.evaluate import auroc
from twrisk.features import FEATURES, MARGIN_FEATURES, technical_features
from twrisk.labels import find_events
from twrisk.splits import walk_forward

OUT = Path(__file__).resolve().parents[2] / "data" / "shap_frozen"
GROUPS = ("日 K", "週 K", "背離", "融資融券")
RISE_BINS = ([0.15, 0.20, 0.30, np.inf], ["15–20%", "20–30%", "30% 以上"])
ID_COLS = ["code", "date", "year", "y", "outcome", "score", "margin_group", "rise_5d", "rise_group",
           "mkt_ret_20", "mkt_group"]


def feature_groups(cols=BASE) -> pd.DataFrame:
    """每個特徵屬於哪一組(日 K / 週 K / 背離 / 融資融券)、指標名稱、公式。"""
    rows = []
    for c in cols:
        if c in MARGIN_FEATURES:
            group, (name, formula) = "融資融券", MARGIN_FEATURES[c]
        else:
            name, formula = FEATURES[c]
            group = "背離" if name.startswith("背離") else "週 K" if c.startswith("w_") else "日 K"
        rows.append({"feature": c, "group": group, "name": name, "formula": formula})
    return pd.DataFrame(rows)


def market_ret_20(tech: pd.DataFrame, min_stocks: int = 30) -> pd.Series:
    """大盤前 20 天漲跌:每天全市場(所有股票,不只事件)`ret_20` 的平均(等權)。有值的不到 30 檔記空值。
    資料包裡沒有加權指數;等權平均比較接近「一般股票」的漲跌,不會被台積電一檔主導。"""
    g = tech.groupby("date")["ret_20"]
    return g.mean().where(g.count() >= min_stocks)


def add_groups(data: pd.DataFrame) -> pd.DataFrame:
    """錯誤分析用的分組欄位(只是標籤,模型沒有用到 rise_5d、mkt_ret_20)。"""
    out = data.copy()
    out["margin_group"] = np.select([out["m_eligible"] == 1, out["m_eligible"] == 0], ["可以融資", "不能融資"],
                                    "沒有資料")
    out["rise_group"] = pd.cut(out["rise_5d"], RISE_BINS[0], labels=RISE_BINS[1], right=False).astype(str)
    out["mkt_group"] = np.select([out["mkt_ret_20"] > 0, out["mkt_ret_20"] <= 0], ["大盤漲", "大盤跌"], "沒有資料")
    return out


def explain(data: pd.DataFrame, cols=BASE) -> pd.DataFrame:
    """開發期三輪:訓練凍結的模型,回傳驗證年每個事件的分數、特徵值、SHAP 值。"""
    cols = list(cols)
    parts = []
    for name, tr, va in walk_forward(data):
        train, valid = data[tr], data[va]
        model = Ensemble(lightgbm, cols).fit(train)
        contrib = np.mean([m.predict(valid[cols], pred_contrib=True) for m in model.models], axis=0)
        raw = np.mean([m.predict(valid[cols], raw_score=True) for m in model.models], axis=0)
        if not np.allclose(contrib.sum(axis=1), raw, rtol=0, atol=1e-6):
            raise AssertionError("SHAP 加起來對不上模型的 raw score —— LightGBM 版本有問題?")
        head = valid.assign(year=int(name[-4:]), score=model.score(valid))
        head = head[[c for c in ID_COLS if c in head.columns]]
        shap = pd.DataFrame(contrib, index=valid.index, columns=[f"shap_{c}" for c in cols] + ["shap_base"])
        parts.append(pd.concat([head, valid[cols], shap], axis=1))
    return pd.concat(parts, ignore_index=True)


def importance(shap_dev: pd.DataFrame, groups: pd.DataFrame):
    """(每個特徵的平均 |SHAP| 與每年名次, 每一組的平均 |組內 SHAP 加總|)。"""
    feats = list(groups["feature"])
    s = shap_dev[[f"shap_{c}" for c in feats]].set_axis(feats, axis=1)
    years = sorted(shap_dev["year"].unique())
    imp = groups.set_index("feature")[["group", "name"]].copy()
    imp["mean_abs_shap"] = s.abs().mean()
    for yr in years:
        imp[f"mean_abs_{yr}"] = s[shap_dev["year"] == yr].abs().mean()
    imp["rank"] = imp["mean_abs_shap"].rank(ascending=False, method="min").astype(int)
    for yr in years:
        imp[f"rank_{yr}"] = imp[f"mean_abs_{yr}"].rank(ascending=False, method="min").astype(int)
    imp = imp.sort_values("rank")

    members = {g: list(groups.loc[groups["group"] == g, "feature"]) for g in GROUPS}
    by_group = pd.DataFrame({g: s[feats].sum(axis=1) for g, feats in members.items()})
    grp = pd.DataFrame({"n_features": groups["group"].value_counts().reindex(list(GROUPS)),
                        "mean_abs_shap": by_group.abs().mean()})
    for yr in years:
        grp[f"mean_abs_{yr}"] = by_group[shap_dev["year"] == yr].abs().mean()
    return imp, grp


def main():
    if hasattr(sys.stdout, "reconfigure"):     # Windows 轉存輸出(cp950)時,✅ 這類符號換成 ?,不會跑完才當掉
        sys.stdout.reconfigure(errors="replace")
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    px = load_prices(adjust=True, with_margin=True)
    tech = technical_features(px)
    data = build_data(px, tech=tech).merge(find_events(px)[KEYS + ["rise_5d"]], on=KEYS, how="left",
                                           validate="one_to_one")
    data["mkt_ret_20"] = data["date"].map(market_ret_20(tech))
    shap_dev = explain(add_groups(data))
    groups = feature_groups()
    imp, grp = importance(shap_dev, groups)

    shap_dev.to_parquet(OUT / "shap_dev.parquet", index=False)
    imp.reset_index().to_csv(OUT / "importance.csv", index=False, encoding="utf-8-sig")
    grp.rename_axis("group").reset_index().to_csv(OUT / "group_importance.csv", index=False,
                                                  encoding="utf-8-sig")
    groups.to_csv(OUT / "features.csv", index=False, encoding="utf-8-sig")

    years = sorted(shap_dev["year"].unique())
    print(f"開發期驗證年的事件 {len(shap_dev):,} 個(資料包 9a226b0775d6 應該是 9,235 個),特徵 {len(BASE)} 個")
    print("模型分數的 AUROC(應該跟 FINAL_TEST 開發期一樣:0.558、0.563、0.552):  " + "  ".join(
        f"{yr} {auroc(g['y'].astype(int), g['score']):.3f}" for yr, g in shap_dev.groupby("year")))
    raw = shap_dev.filter(like="shap_").sum(axis=1)
    print(f"分數(機率平均)和 SHAP 解釋的 log-odds 平均,排序相關 {shap_dev['score'].corr(raw, method='spearman'):.4f}")

    print("\n## 前 15 名(平均 |SHAP|,log-odds)")
    print("  名次  特徵                  組別      指標          三年合計  " + "  ".join(f"{yr} 名次" for yr in years))
    for f, r in imp.head(15).iterrows():
        print(f"  {r['rank']:>3}   {f:20s}  {r['group']:6s}  {r['name']:10s}  {r['mean_abs_shap']:.4f}    "
              + "  ".join(f"{r[f'rank_{yr}']:>7}" for yr in years))
    corr = imp[[f"mean_abs_{yr}" for yr in years]].corr(method="spearman")
    pairs = [(a, b) for i, a in enumerate(years) for b in years[i + 1:]]
    print("  三年的重要性排名相關(Spearman):" + "  ".join(
        f"{a} vs {b} {corr.loc[f'mean_abs_{a}', f'mean_abs_{b}']:.2f}" for a, b in pairs))

    print("\n## 各組合計(每個事件先把組內 SHAP 加起來,再取平均 |SHAP|)")
    for g, r in grp.iterrows():
        print(f"  {g:6s} {int(r['n_features']):>2} 個  {r['mean_abs_shap']:.4f}   "
              + "  ".join(f"{yr} {r[f'mean_abs_{yr}']:.4f}" for yr in years))

    print("\n## 分組欄位(錯誤分析用):每組幾個事件、反轉比例")
    for col in ("year", "margin_group", "rise_group", "mkt_group"):
        t = shap_dev.groupby(col)["y"].agg(["size", "mean"])
        print(f"  {col:13s} " + "  ".join(f"{k} {int(v['size']):,} 個({v['mean']:.1%})"
                                          for k, v in t.iterrows()))
    print(f"\n輸出在 {OUT}(花了 {time.time() - t0:.0f} 秒)")


if __name__ == "__main__":
    main()
