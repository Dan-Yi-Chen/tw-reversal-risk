# XGBoost225：期末簡報與論文方法比較

正式結果使用 **225 欄 XGBoost**，固定設定、三個 seed 的機率平均。開發資料 2016–2023；滾動驗證 2021、2022、2023；歷史測試 2024–2026，最後事件 2026-10-15。資料價格截止 2026-11-16，資料包指紋 `e0d7b104ee98`，資料包擷取日期為 2026-11-17。

| 實驗 | 樣本／分割 | XGBoost225 | 必須一起解讀的比較 |
|---|---|---|---|
| 正式反轉分類 | train 21,259 / test 12,501 | AUROC **0.578170**；AP 0.603309；Top20% 反轉率 62.8549% | LightGBM AUROC 0.576294；配對差異 +0.001875，95% CI [−0.001769, +0.005419] |
| 論文方法共同樣本 | train 20,027 / test 12,250，皆有 100 日完整歷史 | AUROC 0.576715 | LightGBM 0.578101；配對差異 −0.001386 [−0.005360, +0.002687] |
| Kang & Kim 原標籤移植 | ±9%、29 個有效報價；每月抽 600；test 20,400 | weighted AUC 0.698258；macro F1 0.466115；hit-direction AUC 0.535401 | LightGBM macro F1 0.474181 高於 XGBoost；Kang XGB12 0.692991 / 0.446998；LSTM 0.690568 / 0.395882 |
| Chung & Kim 原標籤移植 | 60 個有效報價內最大回撤 >40%；16/2/1/1 季，10 測試季；18,018 筆、688 crash | 季平均 AUROC 0.895064；AP 0.202388 | LGB225 0.898660；Cat225 0.880998；可用 22 欄移植 0.800054；單波動規則 0.881667，AP 0.220474 |

「最佳」受任務、樣本與指標影響。正式全樣本 XGBoost 的 AUROC 點估計最高，不能推論它在共同樣本、macro F1 或所有論文任務都最好。歷史 test 已被專題研究看過；此次採用 XGBoost 在既有比較之後決定，並非新的未觸碰模型選擇 holdout。本次未新增 test 特徵、超參數或門檻搜尋。

來源逐頁對照見 `source_index.csv`。引用的原始研究文件及61個來源Python檔已隨 `sources/` 提供唯讀快照，每個檔案逐byte對照7ccd418的Git物件；第44頁四列另列於 `sources/market_volatility_summary.csv`。

## 檔案對照

| 用途 | 檔案 |
|---|---|
| 可使用的簡報、逐頁修改說明 | `deliverables/` |
| 225 欄完整名稱、固定參數、來源檔 SHA256、選擇歷史 | `protocol.json` |
| 正式各年七項分類／排序數值 | `annual_metrics.csv`、`model_metrics.csv` |
| 配對模型／規則信賴區間 | `comparison_intervals.csv` |
| 門檻與校準 | `classification.csv`、`thresholds.csv`、`calibration.csv` |
| 風險分組與後續下跌／報酬 | `deciles.csv`、`threshold_decile_intervals.csv` |
| 相同 XGBoost 設定下的特徵消融 | `ablation_metrics.csv`、`ablation_intervals.csv` |
| 27 種標籤與 seed 敏感度 | `label_sensitivity.csv`、`seed_metrics.csv` |
| 新舊模型 2019/2020 額外驗證證據 | `earlier_year_validation.csv` |
| XGBoost 原生 exact TreeSHAP | `shap_*.csv`、`shap_audit.json` |
| 實測／繪圖硬體與套件 | `environment_*.json`；Danny 的環境為修改清單提供，並非在此實測 |
| 兩篇參考方法的所有對照結果 | `paper_comparison/*metrics.csv`、`*summary.csv`、`*intervals.csv` |
| 共同樣本／標籤與實作差異 | `paper_comparison/*cohort*.json`、`implementation_audit.json`、`horizon_audit.json` |
| Chung 波形特徵的預測時點修正驗證 | `paper_comparison/pit_verification.json` |
| 舊預測重用與 SHA256 | `paper_comparison/reused_controls.json` |

225 = 原始 66（56 技術 + 10 融資券）+ 個股變化／加速度 132 + 大盤／市場廣度 27。所有欄位直接輸入樹模型；沒有事後只留下少數重要欄位。額外 9 欄為 8 跨市場 + TAIEX 波動度，並非全部國際資料；234 欄開發期平均 AUROC 差 −0.005751，95% CI [−0.026469, +0.013935]，未採用。期貨與選擇權尚未實測。移除融資券家族後開發平均差 −0.007358 [−0.010938, −0.003595]；原 LightGBM 的「全部消融 CI 含 0」不適用於本次結果。

## 論文比較的範圍

- Kang & Kim：XGB12 採訓練期 gain／相關過濾，但沒有重做文中的 70-trial 最佳化。LSTM 為 100×5、4 層×8 hidden；Adam .01、batch512、最多30epoch/patience5 是本次固定移植選擇，並非論文明示的 learning rate。Table II 的 .01 是模型 MB 大小。原資料正規化未充分說明，使用本包記載的固定方式。LSTM 此次 argmax 無 stop-loss 預測，故不能歸因為一般性的架構優劣。
- Chung & Kim：使用作者公開 CatBoost 設定，僅有 35 欄中的 22 欄可移植；缺財報、產業、法人及當地隱含波動度等資料。波形特徵已以當時可知的調整價格重算。缺值處理為 scaler 後補平均，和作者原始資料先補 0 不同；TAIEX 代理市場特徵也不同。屬部分方法移植，不是完整 SOTA 復刻。
- 原論文韓國成績僅作背景，未混入臺灣同一排名。高 tail-risk AUC 與「急漲後反轉」是不同任務。單季僅 1 或 4 個 crash、僅 10 季的配對 bootstrap 與重疊訓練窗均限制推論；未做多重比較校正，CI 不含重訓不確定性。
- 主要 225 欄保留原特徵程式快照；調整因子縮放造成的 DMI/ADX/MFI 浮點 tie 敏感性與實際盤中公布時刻尚未全面修正。P22 波形時點驗證不能當作全部 225 欄皆已通過完整 PIT 認證。沒有交易成本、滑價或可成交回測。

參考：[Kang & Kim, arXiv:2504.02249v2](https://arxiv.org/abs/2504.02249)、[Chung & Kim, IEEE Access 2026](https://doi.org/10.1109/ACCESS.2026.3656717)、[Chung & Kim 作者程式](https://github.com/hwayobi2020/StockCrash)。

## 重現

本包未提交資料、parquet、模型權重或逐事件預測；它們都在 Brian 的 `_archive/`，已忽略。資料需要同指紋的 2016–2026 資料包。**來源 feature commit `7ccd418` 僅代表特徵與 Danny 原始模型設定；不包含本包的新增分析。** 分析版本由本包 `protocol.json` 的程式 SHA256 固定；推送後以這次實際 Git commit 取用。原研究與 Danny 程式均未修改。

Windows / Python 3.11.9 的模型環境參考 `requirements-models.txt`；LSTM 另需 PyTorch 2.10.0+cpu。繪圖使用獨立 Python 3.12.14 環境與 `requirements-plots.txt`。不同版本或平台並未證明逐位元相同。先在個人隔離環境安裝來源專案及套件，不要覆蓋組員的環境。

結果核查不需要原始資料：`python -B verify_results.py`。有本機快取時加 `--predictions`，會獨立從預測重算主模型、共同樣本、Kang 三分類與 Chung 十季各學習模型的 AUROC／AP／F1，並驗證凍結來源與輸入 SHA256。

完整重跑使用新的隔離資料夾，先固定新 protocol 再訓練，不覆寫現有證據：

```powershell
python -B reproduce_new_run.py --name rerun_xgb225 --source './sources/feature_source_7ccd418' --data '資料包的data目錄' --papers
```

在此資料夾執行；`--plan-only` 只列出計畫，不建立檔案。實際重跑建立 `notebooks/brian/sota_review/rerun_xgb225` 和忽略的 `notebooks/brian/_archive/rerun_xgb225`，複製研究程式、固定參數，不讀取舊 control 預測。不要對已發布的原資料夾重新執行 `freeze`。新 protocol 記錄新 parquet bytes 的 SHA256；不同 writer 或版本可能有不同 byte hash，不能直接沿用原 frozen-input protocol 冒充同一次執行。

來源 61 個 Python 檔會比對 SHA256；需同版本與 LF 換行。本包的凍結研究腳本以 `.gitattributes` 保留原 byte，避免 Git 換行轉換破壞分析 SHA256。LSTM 與 CatBoost 全套重訓可能耗時，沒有為了重現圖表而重新搜尋參數。本次重用的非 XGBoost 對照在凍結前核對共同輸入與原預測 SHA，詳列 `reused_controls.json`；新隔離重跑則全部重新訓練。

本次提交保留最新版簡報、模型／繪圖重現程式、結果CSV、環境與來源證據。排版輔助程式、獨立圖片副本及渲染草稿保留本機；簡報成品已包含圖表。`verify_results.py --predictions`可獨立核對本機預測。

本次來源再核對更正：第29頁Danny的SHAP方法未提供，改標Not reported；第44頁不存在的舊路徑已改為隨包來源。來源核對完成時尚未發布；本次分析版本以包含此目錄的實際Git提交為準，7ccd418仍只代表原始程式來源。
