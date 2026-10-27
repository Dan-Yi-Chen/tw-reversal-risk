# 評估方式與基準線

三個人的模型都用**同一套評估**：開發期三輪滾動驗證（驗證 2021、2022、2023），
每一輪報 AUROC（含信賴區間）與 PR-AUC，再跟下面的基準線比。全部由 `twrisk.evaluate` 產生。

## 怎麼用

```python
from twdata import load_prices
from twrisk.labels import find_events, make_labels, MAIN
from twrisk.splits import walk_forward
from twrisk.evaluate import feature_free_baselines, fold_metrics, summary

px = load_prices(adjust=True)
ev = find_events(px)
main = make_labels(px, MAIN, at=ev)

print(summary(feature_free_baselines(ev, main)))     # 基準線，每一輪的 AUROC

for name, tr, va in walk_forward(main):              # 自己的模型
    model.fit(X[tr], y[tr])
    print(name, fold_metrics(y[va], model.predict_proba(X[va])[:, 1], main.loc[va, "date"]))
```

- 二元標籤（主標籤）：`score` 是「反轉（y = 1）」的分數。
- 三類標籤（SOTA）：`score` 是 (樣本數, 3) 的機率，AUROC 用 one-vs-rest 平均。

## 指標

- **主要看 AUROC**，附 95% 信賴區間。**不要只報正確率**：每年的反轉比例不一樣（2021 年 52.6%、2022 年 58.5%、2023 年 52.7%），
  「猜訓練期的多數類」在 2021、2022 年的正確率只有 47.4%、41.5%，比丟銅板還差。
- 信賴區間**整天整天重抽**：同一天常有好幾個事件一起出現、結果高度相關，當成互相獨立會窄得太樂觀。
  實測每一年的區間大約是 ±0.02～0.025，**同一年裡 AUROC 差不到 0.03 不算有差**。
- 2024 年以後是測試期，整個專題只評估一次，不在這裡。**已經在 2026-10-27 評估過**，結果見 [`FINAL_TEST.md`](FINAL_TEST.md)；
  之後再算 2024–2026 的數字都要註明「測試期已經看過」。

## 不用特徵的基準線（2019–2023 開發期）

| 基準線 | 是什麼 |
|---|---|
| 猜多數類 | 永遠猜訓練期比較多的那一類 |
| 打亂標籤 | 隨機分數。不在 0.5 附近的話，是評估流程本身有問題 |
| 漲幅規則 | 只用事件的「高點前 5 天漲幅」排序，方向在訓練期決定 |
| 跌幅規則 | 只用事件的「第一根下跌的跌幅」排序，方向在訓練期決定 |

**主標籤**（反轉 vs 延續）的 AUROC：

| 基準線 | 2021 | 2022 | 2023 | 平均 |
|---|---:|---:|---:|---:|
| 猜多數類 | 0.500 | 0.500 | 0.500 | 0.500 |
| 打亂標籤 | 0.491 | 0.502 | 0.495 | 0.496 |
| 漲幅規則 | 0.505 | 0.492 | 0.491 | 0.496 |
| 跌幅規則 | 0.523 | 0.495 | 0.512 | 0.510 |

**SOTA 標籤**（先漲 / 先跌 / 時間到，事件）的 AUROC：漲幅規則 0.555 / 0.556 / 0.550，跌幅規則 0.537 / 0.509 / 0.505。
漲幅規則的優勢幾乎全部來自分辨「時間到」那一類（漲越多越不會拖到時間到）；先漲、先跌兩類只有 0.49～0.53。

**怎麼讀**：事件本身的大小看不出之後的方向，所以模型的分數要明顯高過 0.51（主標籤）、0.55（SOTA 標籤）
才算學到東西，而且要三年都贏、贏的幅度大過信賴區間。
