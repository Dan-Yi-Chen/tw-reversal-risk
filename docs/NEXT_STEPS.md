# 接下來做什麼（2026-11-18 更新）

給組員：現在做到哪、每個人下一步做什麼。分工照 [`PROJECT_PLAN.md`](PROJECT_PLAN.md)「實作分工」那張表，時程也看那份。
第一次用這個專案的人先照 [`GETTING_STARTED.md`](GETTING_STARTED.md) 匯入資料。
**整理期末報告先看 [`REPORT_KIT.md`](REPORT_KIT.md)**：每一節的結論、數字和圖（中英文各一份）都在那裡。
**試新特徵、算 SHAP、取 LSTM 的序列都有現成的工具**，用法在 [`notebooks/danny/README.md`](../notebooks/danny/README.md)。

## 現在做到哪

| 部分 | 狀態 | 內容 | 看哪份 |
|---|---|---|---|
| 資料 | 已完成 | 台股資料包 `e0d7b104ee98`（2016-01 起，含外部市場資料 13 個序列）、韓股資料包 `993a8af415bf`（群組雲端資料夾） | [`GETTING_STARTED.md`](GETTING_STARTED.md)、[`MARKET_DATA.md`](MARKET_DATA.md)、[`KR_DATA.md`](KR_DATA.md) |
| 標籤 | 已完成 | 主標籤 `MAIN`（±10%、20 天）定案 | [`LABELS.md`](LABELS.md) |
| 特徵 | 已完成 | 技術指標 56 個 + 融資融券 10 個（主力模型用的那一組）；論文指標 9 個、K 線型態 15 個也試過，開發期都沒有幫助 | [`FEATURES.md`](FEATURES.md) |
| 模型 | 大部分完成 | 邏輯迴歸、LightGBM、隨機森林、XGBoost、CatBoost 同一套流程，四種樹模型差不到可以分辨、邏輯迴歸略差；LSTM 還沒接進來 | [`MODEL_COMPARISON.md`](MODEL_COMPARISON.md) |
| 外部資料 | 已完成（11-18） | 9 個外部特徵加進模型沒有幫助；大盤波動高時急漲後比較少反轉，約一半來自之後的大盤反彈（描述性） | [`MARKET_CHECK.md`](MARKET_CHECK.md) |
| 調參、門檻校準 | 已完成（11-18） | 巢狀調參 40 組、樣本權重都沒有比較好，主模型不改；分類指標改看 MCC、平衡正確率；模型分數十等分的實際意義 | [`SETTINGS_CHECK.md`](SETTINGS_CHECK.md) |
| 最終測試 | 已完成 | 台股 2024–2026，AUROC 0.564（11-17 換十年資料包重跑；第一次 0.562） | [`FINAL_TEST.md`](FINAL_TEST.md) |
| 跟 SOTA 比 | 已完成 | 韓股 Kang (2025)、Chung & Kim (2026) 兩篇的任務設定都跑過 | [`KR_SOTA_COMPARISON.md`](KR_SOTA_COMPARISON.md)、[`KR_CHUNG_COMPARISON.md`](KR_CHUNG_COMPARISON.md) |
| 可解釋性（SHAP） | 資料已完成，圖要重畫 | 資料：`notebooks/danny/shap_frozen.py`；圖：Linda 的分支 `feat/linda-shap-analysis`（還沒合併，是舊資料包畫的，要用新資料包重跑再畫） | [`notebooks/danny/README.md`](../notebooks/danny/README.md) |
| 報告用的圖 | 已完成 | 12 張，中英文各一份，`docs/figures/`；重畫用 `notebooks/danny/make_report_figures.py` | [`REPORT_KIT.md`](REPORT_KIT.md) |

## 每個人的下一步

### Brian（模型）

1. **LSTM 接進同一套流程**，跟另外五種模型放在同一張表比。
   - 輸入序列用 `twrisk.sequences.event_sequences`：每個事件到 t+1 為止的 60 天價量，不會用到之後的資料。
   - 台股主標籤：開發期 `walk_forward` 三輪（驗證 2021／2022／2023）＋最終測試 `final_split`；
     分數怎麼存、怎麼比，照 [`MODEL_COMPARISON.md`](MODEL_COMPARISON.md)「給組員」那段。
   - 韓股 Chung 的任務（選做）：照 `notebooks/danny/kr_chung_experiments.py` 的寫法，
     `from kr_chung_crash import build, fold_rows` 拿樣本和折，只在驗證季末評分。
2. **新特徵（急漲路徑、市場情境）**：寫成 `src/twrisk/features/` 的一個函式、附測試，
   用 `python notebooks/danny/try_features.py twrisk.features.檔名:函式名` 跟凍結的 66 個比一次，三條規則都過才算有幫助。
3. **決定韓股 Kang (2025) 的標籤用哪一種**：見 [`KR_DATA.md`](KR_DATA.md)「跟論文的標籤對不上（要決定）」。
4. **確認 Kang (2025) 的作者是一位還是兩位**：見 [`FINAL_TEST.md`](FINAL_TEST.md)「跟論文的數字能不能比」最後一點。

### Linda（特徵、分析與報告）

1. **SHAP**：跑 `python notebooks/danny/shap_frozen.py`，解釋 [`FINAL_TEST.md`](FINAL_TEST.md) 的凍結模型
   （LightGBM，技術指標 56 + 融資融券 10）。前 15 名、各組合計、三年穩定度、相依圖要的資料都在 `data/shap_frozen/`。
   SHAP 只拿來解釋，不要因為它回頭改模型或挑特徵。
   - 錯誤分析也用同一個檔：`shap_dev.parquet` 有開發期分數、標籤和分組欄位（年份、能不能融資、急漲幅度、大盤前 20 天漲跌）。
2. **EDA 與報告的圖**：已經有 12 張（[`REPORT_KIT.md`](REPORT_KIT.md)「圖表清單」）。要改圖就改 `notebooks/danny/make_report_figures.py` 再跑一次；數字一律從各份文件抄，不要自己另外算一份。
3. **報告、簡報主筆**。

### Danny（評估、整合）

- 已完成：起手工具（`try_features.py`、`shap_frozen.py`、LSTM 序列 `twrisk.sequences`）；報告素材與圖（[`REPORT_KIT.md`](REPORT_KIT.md)）；調參、門檻校準（[`SETTINGS_CHECK.md`](SETTINGS_CHECK.md)）。
- 審查 PR、整合期末報告、簡報 H／I 段。

## 大家都要遵守

1. **測試期只拿來評估**：台股 2024–2026、韓股兩篇的測試期都一樣。**調參、挑特徵只能用開發期**
   （台股 `walk_forward` 三輪；韓股 Chung 用驗證季末），開發期差不到 0.03 不算進步。
   新特徵一律用 `notebooks/danny/try_features.py` 量，三條規則都過才算有幫助，不要自己另寫一套。
2. 真的要再跑測試期，先寫好規格（要比什麼、怎麼判讀），而且不能根據結果回頭改模型。
3. 模型結果一律用 `twrisk.evaluate` 算，而且要跟基準線比（[`EVALUATION.md`](EVALUATION.md)）。
4. git：開自己的分支、開 PR，不要直接推 main；`data/` 不進 git。

## 先重跑一次，確認環境沒問題

```bash
pip install -e ".[models]"
python notebooks/danny/model_comparison.py            # 台股五種模型;LightGBM 那一列要跟 FINAL_TEST 一模一樣
python notebooks/danny/kr_chung_crash.py --small 300  # 韓股,1 分鐘試流程(要先匯入韓股資料包)
```

跑不出來或數字對不上，先貼錯誤訊息到群組，不要自己改資料。
