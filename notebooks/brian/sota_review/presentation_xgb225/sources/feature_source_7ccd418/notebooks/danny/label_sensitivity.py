"""標籤敏感度:急漲門檻、天數、上下線換一換,事件數、反轉比例、凍結模型的開發期 AUROC 怎麼變(只用 2016–2023)。

    pip install -e ".[models]"
    python notebooks/danny/label_sensitivity.py      # 約 10 分鐘;結果存 data/label_sensitivity/(不進 git)

27 格 = 急漲門檻(5 天漲 10%、15%、20%)× 天數(10、20、30 個交易日)× 上下線(±7%、±10%、±13%)。
其他都照主標籤:從 t+1 收盤價起算、用收盤價碰線、都沒碰到就看最後一天收盤 ≤ 起點記反轉。
每一格:
  - 事件數、反轉比例:預測日在 2016–2023、標籤完整的事件(2024 年以後的標籤本來就遮掉)
  - 先跌、先漲、都沒碰到各占多少(看標籤是怎麼來的)
  - AUROC:凍結的模型設定(LightGBM、技術指標 56 + 融資融券 10、種子 0/1/2)用那一格的標籤重新訓練,
    開發期 walk_forward 三輪(驗證 2021、2022、2023),三年平均
主標籤那一格(15%、20 天、±10%)應該是 21,498 個、反轉 53.6%、AUROC 0.574(跟 docs/FINAL_TEST.md 的開發期一樣)。

🔴 只是分析,主標籤不改。也不要從 27 格裡挑「最好的」標籤:格子越多,越容易有一格剛好偏高。
"""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from margin_and_mars import MARGIN, TECH, Ensemble, lightgbm
from twdata import load_prices
from twrisk.evaluate import auroc
from twrisk.features import margin_features, technical_features
from twrisk.labels import EVENT_RISE, MAIN, find_events, make_labels
from twrisk.splits import DEV_START, walk_forward

OUT = Path(__file__).resolve().parents[2] / "data" / "label_sensitivity"
BASE = TECH + MARGIN
KEYS = ["code", "date"]
RISES = (0.10, 0.15, 0.20)
HORIZONS = (10, 20, 30)
BARRIERS = (0.07, 0.10, 0.13)


def one_cell(px, feats, events, horizon, barrier) -> dict:
    """一格:事件數、反轉比例、各種結果的比例、開發期三輪的 AUROC。"""
    rule = replace(MAIN, name=f"main_h{horizon}_b{barrier:.2f}", horizon=horizon, up=barrier, down=barrier)
    data = make_labels(px, rule, at=events).merge(feats, on=KEYS, how="left", validate="one_to_one")
    dev = data[data["y"].notna()]
    out = {"horizon": horizon, "barrier": barrier, "events": len(dev), "reversal": float(dev["y"].mean())}
    for k in ("fell_first", "rose_first"):
        out[k] = float((dev["outcome"] == k).mean())
    out["neither"] = 1 - out["fell_first"] - out["rose_first"]
    for name, tr, va in walk_forward(data):
        score = Ensemble(lightgbm, BASE).fit(data[tr]).score(data[va])
        out[f"auroc_{name[-4:]}"] = auroc(data.loc[va, "y"].astype(int), score)
        out[f"n_valid_{name[-4:]}"] = int(va.sum())
    out["auroc"] = float(np.mean([out[f"auroc_{y}"] for y in (2021, 2022, 2023)]))
    return out


def grid(res: pd.DataFrame, value: str, fmt) -> str:
    """一個急漲門檻一張小表:列 = 天數,欄 = 上下線。"""
    lines = []
    for rise, g in res.groupby("rise", sort=True):
        t = g.pivot(index="horizon", columns="barrier", values=value)
        lines.append(f"  急漲 {rise:.0%} 以上     " + "".join(f"±{b:.0%}".rjust(10) for b in t.columns))
        for h, row in t.iterrows():
            lines.append(f"    {h:>2} 天            " + "".join(fmt(v).rjust(10) for v in row))
    return "\n".join(lines)


def main():
    if hasattr(sys.stdout, "reconfigure"):     # Windows 轉存輸出(cp950)時,印不出來的符號換成 ?,不會跑完才當掉
        sys.stdout.reconfigure(errors="replace")
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    px = load_prices(adjust=True, with_margin=True)
    feats = technical_features(px).merge(margin_features(px), on=KEYS, how="left")
    rows = []
    for rise in RISES:
        events = find_events(px, rise=rise)
        for horizon in HORIZONS:
            for barrier in BARRIERS:
                r = {"rise": rise, **one_cell(px, feats, events, horizon, barrier)}
                rows.append(r)
                is_main = (rise, horizon, barrier) == (EVENT_RISE, MAIN.horizon, MAIN.up)
                main_cell = " ← 主標籤" if is_main else ""
                print(f"{time.strftime('%H:%M:%S')} 急漲 {rise:.0%} 以上、{horizon} 天、±{barrier:.0%}:"
                      f"事件 {r['events']:,} 個,反轉 {r['reversal']:.1%}(先跌 {r['fell_first']:.0%}、"
                      f"先漲 {r['rose_first']:.0%}、都沒碰到 {r['neither']:.0%}),"
                      f"AUROC {r['auroc_2021']:.3f} / {r['auroc_2022']:.3f} / {r['auroc_2023']:.3f},"
                      f"平均 {r['auroc']:.3f}{main_cell}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results.csv", index=False, encoding="utf-8-sig")

    print(f"\n## 事件數({DEV_START.year}–2023)")
    print(grid(res, "events", lambda v: f"{int(v):,}"))
    print("\n## 反轉比例")
    print(grid(res, "reversal", lambda v: f"{v:.1%}"))
    print("\n## 都沒碰到的比例(這些事件的標籤看最後一天的漲跌)")
    print(grid(res, "neither", lambda v: f"{v:.0%}"))
    print("\n## 凍結模型的開發期 AUROC(三年平均)")
    print(grid(res, "auroc", lambda v: f"{v:.3f}"))
    print(f"\n結果存在 {OUT / 'results.csv'}(花了 {(time.time() - t0) / 60:.1f} 分鐘)")


if __name__ == "__main__":
    main()
