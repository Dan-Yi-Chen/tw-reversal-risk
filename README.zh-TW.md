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
| 開發期 | 2016–2023：選特徵、選模型都只看這段，滾動驗證 2021、2022、2023 三年 |
| 測試期 | 2024–2026：只拿來評估（模型只用 2016–2023 訓練；2026-10-27 寫好凍結規格才跑） |
| 主模型 | LightGBM，66 個特徵（技術指標 56 個＋融資融券 10 個），參數事先定好、不調 |

## 主要結果

![各年 AUROC：主模型對上不用特徵的基準](docs/figures/zh/03_auroc_by_year.png)

每一年的 AUROC（點）和 95% 信賴區間（直線）。藍綠色是主模型，灰色是不用任何特徵的基準（只看第一根跌了多少）。右邊灰底是測試期。

| | 開發期（2021–2023 平均） | 測試期 2024–2026 |
|---|---:|---:|
| 主模型 AUROC | 0.574 | 0.564（0.546～0.585） |
| 不用特徵的基準 | 0.510 | 0.527 |
| 模型分數最高的 20% 事件，實際反轉比例 | — | 63.3%（全部事件 54.0%） |

- **模型有學到東西，但不多。** 測試期三年合計確定贏基準（+0.038，區間 +0.016～+0.060），但 2024 年沒贏。
- **換模型、加特徵，通常只動 0.01 左右。** 四種樹模型分不出高下，邏輯迴歸略差；三年都有幫助的只有融資融券。多了 2016–2018 年的訓練資料，開發期從 0.558 升到 0.574，測試期幾乎沒變。
- **方向很難猜。** 在韓股照 SOTA 論文的任務重跑，我們的 AUC 比論文高，但高分來自猜「會不會大波動」；「先跌還是先漲」在台股、韓股都只有 0.54～0.59。

AUROC：隨便挑一個反轉事件和一個延續事件，模型給反轉事件比較高分的機率；0.5 是瞎猜，1 是全對。
完整的結果、每一節的數字和圖：[`docs/REPORT_KIT.md`](docs/REPORT_KIT.md)。

## 怎麼開始

| 你要做什麼 | 看哪裡 |
|---|---|
| 整理期末報告、做投影片 | [`docs/REPORT_KIT.md`](docs/REPORT_KIT.md)；圖在 [`docs/figures/`](docs/figures/)（中文 `zh/`、英文 `en/`） |
| 第一次用：安裝、匯入資料包（約 10 分鐘） | [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md) |
| 試新特徵、算 SHAP、取 LSTM 的輸入序列 | [`notebooks/danny/README.md`](notebooks/danny/README.md) |
| 改程式、開 PR | [`CONTRIBUTING.md`](CONTRIBUTING.md) |

已經拿到資料包（`twdata_tidy_2016-01-04_2026-11-16_e0d7b104ee98.zip`）的話，在專案資料夾執行下面一行，就會建環境、安裝、測試、匯入、檢查。跑完印出的指紋要是 `e0d7b104ee98`。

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
| 期末報告素材：每一節的結論、數字、圖 | [`docs/REPORT_KIT.md`](docs/REPORT_KIT.md) |
| 題目定義、分工、時程 | [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) |
| 現在做到哪、每個人的下一步 | [`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md) |
| 事件、標籤、怎麼切資料 | [`docs/LABELS.md`](docs/LABELS.md) |
| 標籤換別的參數，結論變不變 | [`docs/LABEL_SENSITIVITY.md`](docs/LABEL_SENSITIVITY.md) |
| 特徵的公式，和每一組有沒有幫助 | [`docs/FEATURES.md`](docs/FEATURES.md) |
| 評估方式、不用特徵的基準線 | [`docs/EVALUATION.md`](docs/EVALUATION.md) |
| 五種模型比較 | [`docs/MODEL_COMPARISON.md`](docs/MODEL_COMPARISON.md) |
| 最終測試（2024–2026） | [`docs/FINAL_TEST.md`](docs/FINAL_TEST.md) |
| 跟韓股 SOTA 論文比 | [`docs/KR_SOTA_COMPARISON.md`](docs/KR_SOTA_COMPARISON.md)（Kang 2025）、[`docs/KR_CHUNG_COMPARISON.md`](docs/KR_CHUNG_COMPARISON.md)（Chung & Kim 2026） |
| 韓股資料 | [`docs/KR_DATA.md`](docs/KR_DATA.md) |
| 資料層：指令、資料夾、資料來源、正式文件的寫法 | [`docs/DATA_LAYER.md`](docs/DATA_LAYER.md) |
| 台股資料的 14 個坑，和本專案怎麼處理 | [`docs/DATA_HAZARDS.md`](docs/DATA_HAZARDS.md) |
| 每個欄位的意思（自動產生） | [`docs/SCHEMA.md`](docs/SCHEMA.md) |
| 新手上路：安裝到拿到資料 | [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md) |
| 協作規則：環境、命名、新增資料來源 | [`CONTRIBUTING.md`](CONTRIBUTING.md) |
| 各人的實驗區 | [`notebooks/README.md`](notebooks/README.md) |
