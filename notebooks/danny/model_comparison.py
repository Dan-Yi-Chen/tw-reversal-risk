"""五種模型同一套流程:邏輯迴歸、LightGBM、隨機森林、XGBoost、CatBoost(主標籤;技術指標 56 個 + 融資融券 10 個)。
結果與凍結規格見 docs/MODEL_COMPARISON.md。

    pip install -e ".[models]"
    python notebooks/danny/model_comparison.py          # 全部約 10 分鐘;結果存 data/model_comparison/(不進 git)

1. 開發期三輪(驗證 2021、2022、2023):每個模型的 AUROC(整天重抽 1000 次的區間)、PR-AUC
2. 最終測試 2024–2026(分年 + 合計):AUROC、PR-AUC、正確率 / 精確率 / 召回率 / F1(門檻 0.5)、前 20% 反轉率,
   以及每個模型跟 LightGBM 的 AUROC 差距(同一批事件、整天重抽)

模型參數全部事先定好、不調(見 model_zoo.MODELS)。要加模型:在 model_zoo 加一行就好,這支不用動。
🔴 台股測試期 2026-10-27 已經看過。之後要調參只能用開發期三輪,再跑這支的 2024–2026 數字要註明「測試期已經看過」。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from margin_and_mars import MARGIN, TECH, day_bootstrap_diff
from model_zoo import MODELS, fit_score
from twdata import load_prices
from twrisk.evaluate import auroc, average_precision, bootstrap_ci
from twrisk.features import margin_features, technical_features
from twrisk.labels import MAIN, find_events, make_labels
from twrisk.splits import final_split, walk_forward

OUT = Path(__file__).resolve().parents[2] / "data" / "model_comparison"
COLS = TECH + MARGIN
BASE = "LightGBM"            # 差距都是「某模型 − LightGBM」


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    px = load_prices(adjust=True, with_margin=True)
    ev = find_events(px)
    feats = technical_features(px).merge(margin_features(px), on=["code", "date"], how="left")
    data = make_labels(px, MAIN, at=ev, include_holdout=True).merge(feats, on=["code", "date"], how="left")
    results = {"features": {"tech": len(TECH), "margin": len(MARGIN)}, "dev": {}, "test": {}}

    log(f"## 開發期三輪(特徵 {len(COLS)} 個;AUROC 附整天重抽 1000 次的 95% 區間)")
    for fold, tr, va in walk_forward(data):
        yr = fold[-4:]
        train, valid = data[tr], data[va]
        y, dates = valid["y"].astype(int).to_numpy(), valid["date"].to_numpy()
        log(f"[{yr}] 訓練 {tr.sum():,} 個事件、驗證 {va.sum():,} 個,反轉 {y.mean():.1%}")
        for name, (make, seeds) in MODELS.items():
            s = fit_score(make, seeds, train, valid, COLS)
            lo, hi = bootstrap_ci(y, s, dates, 1000, 0)
            results["dev"].setdefault(name, {})[yr] = {"auroc": auroc(y, s), "lo": lo, "hi": hi, "pr_auc": average_precision(y, s)}
            log(f"  {name:8s} AUROC {auroc(y, s):.3f} [{lo:.3f}, {hi:.3f}]  PR-AUC {average_precision(y, s):.3f}")
    for name in MODELS:
        r = results["dev"][name]
        log(f"  {name:8s} 開發期平均 AUROC {np.mean([v['auroc'] for v in r.values()]):.3f}")

    tr, te = final_split(data)
    train, test = data[tr], data[te]
    y_all, dates_all = test["y"].astype(int).to_numpy(), test["date"].to_numpy()
    years = test["date"].dt.year.astype(str).to_numpy()
    groups = {g: years == g for g in sorted(set(years))} | {"2024–2026": np.ones(len(y_all), bool)}
    log(f"\n## 最終測試:訓練 {tr.sum():,} 個事件(到 {train['date'].max().date()}),測試 {te.sum():,} 個"
        f"(到 {test['date'].max().date()})。🔴 測試期已經看過")
    scores = {}
    for name, (make, seeds) in MODELS.items():
        t0 = time.time()
        scores[name] = fit_score(make, seeds, train, test, COLS)
        np.save(OUT / f"test_score_{name}.npy", scores[name].astype("float32"))
        log(f"  {name} 訓練 + 預測 {time.time() - t0:.0f} 秒")
    for g, m in groups.items():
        y, dates = y_all[m], dates_all[m]
        log(f"\n[{g}] {m.sum():,} 個事件,反轉 {y.mean():.1%}(全部猜反轉的正確率就是這個數字)")
        for name in MODELS:
            s = scores[name][m]
            lo, hi = bootstrap_ci(y, s, dates, 1000, 0)
            p = (s >= 0.5).astype(int)
            top = s >= np.quantile(s, 0.8)
            d, dlo, dhi = day_bootstrap_diff(y, scores[BASE][m], s, dates) if name != BASE else (0.0, 0.0, 0.0)
            results["test"].setdefault(name, {})[g] = {
                "n": int(m.sum()), "auroc": auroc(y, s), "lo": lo, "hi": hi, "pr_auc": average_precision(y, s),
                "acc": accuracy_score(y, p), "precision": precision_score(y, p), "recall": recall_score(y, p),
                "f1": f1_score(y, p), "top20_rate": float(y[top].mean()), "diff_vs_base": [d, dlo, dhi]}
            log(f"  {name:8s} AUROC {auroc(y, s):.3f} [{lo:.3f}, {hi:.3f}]  PR-AUC {average_precision(y, s):.3f}  "
                f"正確率 {accuracy_score(y, p):.1%}  精確率 {precision_score(y, p):.1%}  召回率 {recall_score(y, p):.1%}  "
                f"F1 {f1_score(y, p):.3f}  前 20% {y[top].mean():.1%}"
                + (f"  vs {BASE} {d:+.3f} [{dlo:+.3f}, {dhi:+.3f}]" if name != BASE else ""))
    test[["code", "date", "y"]].to_parquet(OUT / "test_events.parquet", index=False)
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log("完成")


if __name__ == "__main__":
    main()
