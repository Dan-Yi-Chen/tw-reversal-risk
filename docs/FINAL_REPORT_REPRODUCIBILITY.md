# 期末報告：XGBoost225與參考方法比較

本次期末主模型為225欄XGBoost。完整程式、表格、實驗限制與環境位於[研究入口](../notebooks/brian/sota_review/presentation_xgb225/README.md)，[最新版簡報與修改清單](../notebooks/brian/sota_review/presentation_xgb225/deliverables/)可直接取用。

| 比較範圍 | XGBoost225 | 同條件比較與解讀 |
|---|---|---|
| 正式反轉任務，test12,501 | AUROC .578170，AP .603309，Top20反轉率62.8549% | LightGBM .576294；差+.001875，配對CI [−.001769,+.005419]，架構差異未確立 |
| 共同100日歷史樣本，test12,250 | AUROC .576715 | LightGBM .578101；此處是重新訓練的不同樣本，不能混入主結果 |
| Kang三分類移植，test20,400 | weightedAUC .698258；macroF1 .466115；hit-directionAUC .535401 | 障礙是否到達／timeout較好分辨，方向仍弱；LGB macroF1 .474181較高 |
| Chung尾端風險移植，10季 | 季平均AUROC .895064，AP .202388 | LGB225 .898660；Cat225 .880998；可用22欄移植.800054；波動規則AP .220474最高 |

225欄取用：[完整名稱、順序與分組](../notebooks/brian/sota_review/presentation_xgb225/feature_manifest.csv)；[固定參數、來源SHA256與資料指紋](../notebooks/brian/sota_review/presentation_xgb225/protocol.json)。使用全部225欄輸入樹模型，並非事後刪成少數重要欄位。225=66基礎+132個股動態+27臺股市場廣度；額外9欄（8跨市場+TAIEX波動）未呈現可靠開發平均增益，期貨／選擇權尚未測試。

主要數字：[模型表](../notebooks/brian/sota_review/presentation_xgb225/model_metrics.csv)、[年度表](../notebooks/brian/sota_review/presentation_xgb225/annual_metrics.csv)、[配對CI](../notebooks/brian/sota_review/presentation_xgb225/comparison_intervals.csv)、[消融](../notebooks/brian/sota_review/presentation_xgb225/ablation_intervals.csv)、[論文共同任務](../notebooks/brian/sota_review/presentation_xgb225/paper_comparison/main_metrics.csv)、[Kang原標籤](../notebooks/brian/sota_review/presentation_xgb225/paper_comparison/kang_metrics.csv)、[Chung原標籤](../notebooks/brian/sota_review/presentation_xgb225/paper_comparison/chung_summary.csv)。

資料2016–2026、價格截至2026-11-16，資料包2026-11-17擷取，指紋e0d7b104ee98。主訓練2016–2023、標籤成熟test2024–2026截至10/15；train21,259/test12,501。原FinMind管線與官方補充的完整定義、不同硬體／套件環境及逐頁資料來源見研究入口與簡報備註。

特徵來源固定為commit7ccd418，不代表新增分析已存在該commit。本包分析程式SHA256記於protocol，推送後以實際提交版本取用。研究過程曾檢視歷史test，主模型採用在既有比較之後；沒有新增test調參，亦不能稱新未觸碰holdout。Kang/Chung皆為明示差異的部分移植，不宣稱完整SOTA復刻或跨市場分數勝利。調整因子浮點tie與實際發布時刻仍非全部225欄的完整PIT認證；沒有成本、滑價及可成交回測。

[獨立結果核查](../notebooks/brian/sota_review/presentation_xgb225/verify_results.py)可在無資料情況檢查CSV，有私有預測快取時可重算指標。[隔離重跑入口](../notebooks/brian/sota_review/presentation_xgb225/reproduce_new_run.py)建立新的Brian結果與快取目錄，固定參數、重新建置輸入與protocol，不覆寫歷史證據。大資料／權重不進Git。

舊LightGBM225的2019/2020額外驗證已彙整於[年度驗證證據](../notebooks/brian/sota_review/presentation_xgb225/earlier_year_validation.csv)，含原預測SHA256。本次僅發布最新研究包，沒有修改共享src或notebooks/danny。原13段錄音保留，已改頁面需重錄旁白。

逐頁來源與SHA256見[來源索引](../notebooks/brian/sota_review/presentation_xgb225/source_index.csv)；[凍結來源](../notebooks/brian/sota_review/presentation_xgb225/sources/README.md)含61個原始Python檔與引用文件，可在沒有遠端分支存取權時核查。新版第29頁Danny的SHAP方法明示未提供；第44頁來源路徑已補正。本機來源物件已核對，遠端最新main因缺登入憑證尚未線上確認。
