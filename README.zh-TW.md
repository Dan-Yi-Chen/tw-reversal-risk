# tw-reversal-risk

[![CI](https://github.com/Dan-Yi-Chen/tw-reversal-risk/actions/workflows/ci.yml/badge.svg)](https://github.com/Dan-Yi-Chen/tw-reversal-risk/actions/workflows/ci.yml)

[English](README.md) · 繁體中文

**Short-Term Reversal Risk Classification after Uptrends in Taiwan Equities**
台灣股票上漲趨勢後之短期反轉風險預測（課程專題，Team 3 Group A：Danny、Linda、Brian）

## 這是什麼專題

股票 5 天內漲 15% 以上、創高之後第一次收跌，就在那天收盤後預測：接下來 20 個交易日，收盤價會**先跌 10%（反轉）**還是**先漲 10%（延續）**。這是一個分類題，用在「漲多之後要不要先避開」的風險控管。

| 項目 | 內容 |
|---|---|
| 資料 | 台股上市、上櫃、創新板普通股，含已下市公司，2016-01-04～2026-11-16；事件 33,999 個；另有外部市場資料 13 個序列 |
| 開發期 | 2016–2023：比較特徵和模型用這段，滾動驗證 2021、2022、2023 三年 |
| 測試期 | 2024–2026：只拿來評估；但 225 個輸入和 XGBoost 是看過較早的測試結果之後才採用的，不算完全沒碰過 |
| 主模型 | XGBoost，225 個輸入（基礎 66 個＋個股變化 132 個＋大盤 27 個），參數事先定好、不調，三個種子平均 |
| 資料集 | [33,999 個事件，含標籤、全部輸入、模型分數](docs/DATASET.md)；不用股價資料就能重訓主模型 |

## 主要結果

| 期間 | 事件 | 反轉比例 | 不用特徵的基準 AUROC | 主模型 AUROC |
|---|---:|---:|---:|---:|
| 2021 | 4,176 | 52.5% | 0.522 | 0.586 |
| 2022 | 2,319 | 58.4% | 0.496 | 0.568 |
| 2023 | 2,749 | 52.7% | 0.512 | 0.582 |
| 2024 | 3,570 | 55.7% | 0.533 | 0.544 |
| 2025 | 3,485 | 50.6% | 0.525 | 0.593 |
| 2026（到 10/15） | 5,446 | 55.0% | 0.521 | 0.591 |
| **測試期 2024–2026** | 12,501 | 54.0% | 0.527 | **0.578**（0.551～0.604） |

2021–2023 是驗證年，每一年都用更早的資料訓練。AUROC：隨便挑一個反轉事件和一個延續事件，模型給反轉事件比較高分的機率；0.5 是瞎猜，1 是全對。

- **模型有學到東西，但不多。** 測試期贏基準 0.052（95% 區間 0.026～0.074）；分數最高的 20% 事件有 62.9% 反轉，全部事件是 54.0%。
- **2024 年比較弱**，只贏 0.011（−0.015～+0.037）。8 月大跌之後模型把分數調低，但那段事件照常反轉；這只解釋了一部分（[`weaker_2024.py`](notebooks/report_checks/weaker_2024.py)）。
- **換模型差不多。** 同樣 225 個輸入，LightGBM 0.576、CatBoost 和隨機森林 0.573、邏輯迴歸 0.567，跟 XGBoost 的差距都不能確定。
- **融資融券在開發期有幫助**：拿掉之後 2021–2023 平均少 0.007（0.004～0.011）。

第一次凍結的模型（LightGBM、66 個特徵）在同一批測試事件是 0.564（0.546～0.585）；`docs/` 裡期末報告之前寫的文件講的是那個模型。
正式結果表：[`presentation_xgb225`](notebooks/brian/sota_review/presentation_xgb225/README.md)。

## 怎麼開始

| 你要做什麼 | 看哪裡 |
|---|---|
| 只想重訓主模型、看結果（約 20 秒，不用股價資料） | [`docs/DATASET.md`](docs/DATASET.md) |
| 核對期末報告的數字 | [`notebooks/report_checks/README.md`](notebooks/report_checks/README.md) |
| 第一次用：安裝、匯入資料包（約 10 分鐘） | [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md) |
| 試新特徵、算 SHAP、取 LSTM 的輸入序列 | [`notebooks/danny/README.md`](notebooks/danny/README.md) |
| 改程式、開 PR | [`CONTRIBUTING.md`](CONTRIBUTING.md) |

股價原始資料因為來源的使用條款不能公開轉傳，資料包只在組內。已經拿到資料包（`twdata_tidy_2016-01-04_2026-11-16_e0d7b104ee98.zip`）的話，在專案資料夾執行下面一行，就會建環境、安裝、測試、匯入、檢查。跑完印出的指紋要是 `e0d7b104ee98`。

Windows：

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 -Import C:\Users\你\Downloads\twdata_tidy_2016-01-04_2026-11-16_e0d7b104ee98.zip
```

Mac／Linux：

```bash
IMPORT=~/Downloads/twdata_tidy_2016-01-04_2026-11-16_e0d7b104ee98.zip bash run.sh
```

## 各文件在哪裡

| 主題 | 文件 |
|---|---|
| 主模型：設定、輸入清單、正式結果表 | [`presentation_xgb225`](notebooks/brian/sota_review/presentation_xgb225/README.md) |
| 事件資料集：怎麼產生、欄位、已知錯誤 | [`docs/DATASET.md`](docs/DATASET.md) |
| 期末報告的數字重算 | [`notebooks/report_checks/README.md`](notebooks/report_checks/README.md) |
| 第一次凍結模型的完整結果和圖 | [`docs/REPORT_KIT.md`](docs/REPORT_KIT.md) |
| 題目定義、分工、時程 | [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) |
| 專案狀態 | [`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md) |
| 事件、標籤、怎麼切資料 | [`docs/LABELS.md`](docs/LABELS.md) |
| 標籤換別的參數，結論變不變 | [`docs/LABEL_SENSITIVITY.md`](docs/LABEL_SENSITIVITY.md) |
| 特徵的公式，和每一組有沒有幫助 | [`docs/FEATURES.md`](docs/FEATURES.md) |
| 評估方式、不用特徵的基準線 | [`docs/EVALUATION.md`](docs/EVALUATION.md) |
| 五種模型比較 | [`docs/MODEL_COMPARISON.md`](docs/MODEL_COMPARISON.md) |
| 第一次最終測試（LightGBM、66 個特徵） | [`docs/FINAL_TEST.md`](docs/FINAL_TEST.md) |
| 跟韓股 SOTA 論文比 | [`docs/KR_SOTA_COMPARISON.md`](docs/KR_SOTA_COMPARISON.md)（Kang 2025）、[`docs/KR_CHUNG_COMPARISON.md`](docs/KR_CHUNG_COMPARISON.md)（Chung & Kim 2026） |
| 韓股資料 | [`docs/KR_DATA.md`](docs/KR_DATA.md) |
| 資料層：指令、資料夾、資料來源、正式文件的寫法 | [`docs/DATA_LAYER.md`](docs/DATA_LAYER.md) |
| 台股資料的 14 個坑，和本專案怎麼處理 | [`docs/DATA_HAZARDS.md`](docs/DATA_HAZARDS.md) |
| 每個欄位的意思（自動產生） | [`docs/SCHEMA.md`](docs/SCHEMA.md) |
| 新手上路：安裝到拿到資料 | [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md) |
| 協作規則：環境、命名、新增資料來源 | [`CONTRIBUTING.md`](CONTRIBUTING.md) |
| 各人的實驗區 | [`notebooks/README.md`](notebooks/README.md) |
