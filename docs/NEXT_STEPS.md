# 專案狀態（2026-12-28 更新）

期末報告的實驗都做完了，程式和結果表都在這個 repo。11-18 的待辦清單已經結束，內容可以從 git 歷史找到。

| 部分 | 結果 | 看哪份 |
|---|---|---|
| 主模型 | XGBoost、225 個輸入，測試期 AUROC 0.578（0.551～0.604） | [`presentation_xgb225`](../notebooks/brian/sota_review/presentation_xgb225/README.md) |
| 第一次凍結的模型 | LightGBM、66 個特徵，測試期 0.564；期末報告不當主模型 | [`FINAL_TEST.md`](FINAL_TEST.md)、[`REPORT_KIT.md`](REPORT_KIT.md) |
| 模型比較、論文方法移植 | 五種模型、Kang 和 Chung 兩篇的方法 | [`presentation_xgb225`](../notebooks/brian/sota_review/presentation_xgb225/README.md) |
| SHAP、錯誤分析 | 開發期 | [`notebooks/linda`](../notebooks/linda/README.md) |
| 報告數字核對 | 表 1.2、§3.1.4、§5.1.1、§6.1.1、§6.6、§6.9、§7.3 都能重跑 | [`notebooks/report_checks`](../notebooks/report_checks/README.md) |
| 事件資料集 | 33,999 個事件，不用股價資料就能重訓主模型 | [`DATASET.md`](DATASET.md) |

## 還沒做的

- 四個資料錯誤（[`DATASET.md`](DATASET.md#known-errors)）還留在資料包 `e0d7b104ee98` 裡；報告的數字都是用這一版算的，所以沒有改。
- 沒有新的、沒看過的測試資料。之後再改模型，要等 2026-10 以後的事件累積夠多才有辦法驗證。

## 要改東西的話

1. 測試期 2024–2026 只拿來評估，不能拿來調參、挑特徵。
2. 模型結果一律用 `twrisk.evaluate` 算，而且要跟基準線比（[`EVALUATION.md`](EVALUATION.md)）。
3. 開自己的分支、開 PR，不要直接推 main；`data/` 不進 git。股價資料和資料包不能公開。
