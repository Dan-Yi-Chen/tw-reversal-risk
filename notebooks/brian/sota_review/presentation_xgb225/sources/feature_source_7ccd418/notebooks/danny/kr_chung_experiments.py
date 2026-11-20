"""韓股 × Chung & Kim (2026) 的崩跌任務:在驗證季末試兩個做法,看我們的模型能不能贏「只用 60 日波動度」。
結果與凍結規格見 docs/KR_CHUNG_COMPARISON.md 的「驗證季末:兩個做法」。

    python notebooks/danny/kr_chung_experiments.py --small 600   # 只取 600 檔試流程,數字不算
    python notebooks/danny/kr_chung_experiments.py               # 全部,約 15 分鐘;輸出 data/kr_chung/experiments_val.json

做法 1:訓練時拿掉 COVID 那一季(季末 2019-12-30,之後 60 天 77% 的股票跌超過 40%),或那一季每一筆只算 0.1 筆。
做法 2:標籤改成扣掉大盤(y_mkt):股價 ÷ 所屬板的指數(KOSPI / KOSDAQ),之後 60 天由高點往下跌超過 40%。
模型 = LightGBM 凍結版(台股最終測試那一組),一個參數不改;特徵組跟 kr_chung_crash.py 一樣。

🟢 只用每折的 2 個驗證季末評分,每一折自己的測試季末不用。每個驗證季末各算 AUC(只比同一天的股票,跟測試季末一樣),
兩季平均 = 這一折的分數;差距的 95% 區間以折為單位(配對 t)。
⚠️ 論文的切法裡,第 k 折的第 2 個驗證季末就是第 k−1 折的測試季末(同一天、不同模型),所以另外列「只看第 1 個驗證季末」。
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

from kr_chung_crash import MARKET, OUT, SIMPLE, build, fold_rows, log
from margin_and_mars import TECH, lightgbm
from model_zoo import SEEDS, fit_score
from twrisk.evaluate import auroc

COVID = pd.Timestamp("2019-12-30")
FEATS = {"簡單統計 6": SIMPLE, "技術指標 56": TECH, "全部": TECH + SIMPLE + MARKET}
LABELS = {"原標籤": "y", "扣大盤": "y_mkt"}
VARIANTS = ("原樣", "拿掉 COVID 季", "COVID 季權重 0.1", "用扣大盤標籤訓練")
BASE = "只用 rvol_60"
T = "技術指標 56"                     # 我們的模型;先講好要看的比較都用這一組


def variants(tr: pd.DataFrame) -> dict:
    """訓練方式 → (訓練列, 每筆權重)。"""
    covid = (tr["date"] == COVID).to_numpy()
    return {"原樣": (tr, None),
            "拿掉 COVID 季": (tr[~covid], None),
            "COVID 季權重 0.1": (tr, np.where(covid, 0.1, 1.0)),
            "用扣大盤標籤訓練": (tr.assign(y=tr["y_mkt"]), None)}


def quarter_aucs(va: pd.DataFrame, scores: dict) -> dict:
    """每種標籤、每個驗證季末各一個 AUC。scores = 標籤 → 分數(只用 rvol_60 時兩種標籤的方向可能不同)。"""
    dates = va["date"].to_numpy()
    return {lab: [auroc(va[col].to_numpy()[dates == t], scores[lab][dates == t]) for t in np.unique(dates)]
            for lab, col in LABELS.items()}


def paired(r: pd.DataFrame, a: str, b: str, label: str, folds: list, which: str = "auc") -> dict:
    """b − a:平均差、95% 區間(以折為單位的配對 t)、贏幾折。"""
    def get(arm):
        return r[(r["arm"] == arm) & (r["label"] == label)].set_index("fold").loc[folds, which].to_numpy()
    x, y = get(a), get(b)
    d = y - x
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return {"a": a, "b": b, "label": label, "folds": folds, "which": which, "a_mean": float(x.mean()), "b_mean": float(y.mean()),
            "diff": float(d.mean()), "lo": float(d.mean() - h), "hi": float(d.mean() + h), "wins": int((d > 0).sum()), "n": len(d)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", type=int, default=0)
    a = ap.parse_args()
    d, folds, _, fp = build(a.small)
    covid_qi = int(d.loc[d["date"] == COVID, "qi"].iloc[0])
    with_covid = [k for k, f in enumerate(folds) if f["train"][0] <= covid_qi <= f["train"][1]]
    assert with_covid == list(range(2, 10)), with_covid
    all_folds = list(range(len(folds)))
    rows = []

    def add(k, arm, aucs):
        for lab, v in aucs.items():
            rows.append({"fold": k, "arm": arm, "label": lab, "auc_q": v, "auc": float(np.mean(v)), "auc_first": v[0]})

    for k, f in enumerate(folds):
        tr, va = fold_rows(d, f, "train"), fold_rows(d, f, "val")
        log(f"折 {k}:訓練 {len(tr):,} 筆(COVID 季 {int((tr['date'] == COVID).sum()):,} 筆),驗證季末 "
            f"{va['date'].min().date()}、{va['date'].max().date()} 共 {len(va):,} 筆,崩跌 {va['y'].mean():.1%}(扣大盤 {va['y_mkt'].mean():.1%})")
        sign = {lab: 1.0 if auroc(tr[col], tr["rvol_60"]) >= 0.5 else -1.0 for lab, col in LABELS.items()}
        add(k, BASE, quarter_aucs(va, {lab: sign[lab] * va["rvol_60"].to_numpy() for lab in LABELS}))
        for vname, (t, w) in variants(tr).items():
            for fname, cols in FEATS.items():
                s = fit_score(lightgbm, SEEDS, t, va, cols, weight=w)
                add(k, f"{fname}|{vname}", quarter_aucs(va, {lab: s for lab in LABELS}))
    r = pd.DataFrame(rows)

    log(f"\n## 驗證季末 AUC(每折 2 季平均)。斜線左邊 = 第 {with_covid[0]}–{with_covid[-1]} 折(訓練含 COVID 季),右邊 = 全部 {len(folds)} 折")
    for lab in LABELS:
        log(f"[{lab}]  " + "  |  ".join(FEATS))
        for vname in VARIANTS:
            cells = []
            for fname in FEATS:
                x = r[(r["arm"] == f"{fname}|{vname}") & (r["label"] == lab)].set_index("fold")["auc"]
                cells.append(f"{x.loc[with_covid].mean():.3f} / {x.mean():.3f}")
            log(f"  {vname}:" + "  |  ".join(cells))
        x = r[(r["arm"] == BASE) & (r["label"] == lab)].set_index("fold")["auc"]
        log(f"  {BASE}:{x.loc[with_covid].mean():.3f} / {x.mean():.3f}")

    checks = {"1. 拿掉 COVID 季有沒有幫助(原標籤,第 2–9 折)": (f"{T}|原樣", f"{T}|拿掉 COVID 季", "原標籤", with_covid),
              "2. 拿掉 COVID 季之後贏不贏 rvol_60(原標籤,第 2–9 折)": (BASE, f"{T}|拿掉 COVID 季", "原標籤", with_covid),
              "3. 用扣大盤標籤訓練,對論文的任務有沒有幫助(原標籤,全部 10 折)": (f"{T}|原樣", f"{T}|用扣大盤標籤訓練", "原標籤", all_folds),
              "4. 扣大盤的任務上贏不贏 rvol_60(扣大盤標籤,全部 10 折)": (BASE, f"{T}|用扣大盤標籤訓練", "扣大盤", all_folds)}
    log(f"\n## 先講好要看的四個比較({T};差距 = 後者 − 前者,95% 區間以折為單位)")
    summary = {}
    for name, (arm_a, arm_b, lab, fl) in checks.items():
        p, p1 = paired(r, arm_a, arm_b, lab, fl), paired(r, arm_a, arm_b, lab, fl, "auc_first")
        summary[name] = {"two_quarters": p, "first_quarter_only": p1}
        verdict = "有差" if p["lo"] > 0 or p["hi"] < 0 else "分不出來"
        log(f"  {name}\n    {arm_a} {p['a_mean']:.3f} → {arm_b} {p['b_mean']:.3f}:{p['diff']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}],"
            f"{p['n']} 折贏 {p['wins']} 折 → {verdict}\n"
            f"    只看第 1 個驗證季末:{p1['diff']:+.3f} [{p1['lo']:+.3f}, {p1['hi']:+.3f}],贏 {p1['wins']} 折")

    log(f"\n## 各折({T},原標籤 / 扣大盤標籤)")
    for k, f in enumerate(folds):
        cells = []
        for arm in (BASE, *(f"{T}|{v}" for v in VARIANTS)):
            x = r[(r["arm"] == arm) & (r["fold"] == k)].set_index("label")["auc"]
            cells.append(f"{x['原標籤']:.3f}/{x['扣大盤']:.3f}")
        log(f"  折 {k}:" + "  ".join(cells))
    log("  (順序:" + "、".join((BASE, *VARIANTS)) + ")")

    if not a.small:
        out = {"fingerprint": fp, "folds": folds, "covid": str(COVID.date()), "with_covid": with_covid, "rows": rows, "checks": summary}
        (OUT / "experiments_val.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log("完成")


if __name__ == "__main__":
    main()
