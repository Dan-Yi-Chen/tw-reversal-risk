# 圖表資料字典與研究證據

對應文件：[研究結果報告](../05_research_story.md)、[特徵清單與定義](../04_feature_catalog.md)。資料依`cohort`及`phase`區分研究母體與階段，跨母體分數不直接視為特徵增量。

| 新增的整段研究資料 | 查什麼 |
|---|---|
| [research_journey.json](research_journey.json) | 研究問題與六階段圖00的做法、發現與範圍 |
| [research_evidence.csv](research_evidence.csv) | 74筆歷史結果，含中文模型／特徵名稱、階段、母體、期間、指標及完整原來源列與SHA256 |
| [reader_names.json](reader_names.json) | 圖表名稱、模型識別碼與90欄中文名稱 |
| [historical_feature_sets.json](historical_feature_sets.json) | 早期27、早期27+路徑5、24／48／64、消融31與候選90的精確清單 |
| [early27_feature_catalog.csv](early27_feature_catalog.csv) | 早期13,700事件流程的27欄公式；與後續90欄字典分開 |

`research_evidence.csv`的`early13700`、`danny15040`、`extended18605`指不同研究母體，`validation2024`為首次固定2024評估；來源排名的`period`是其餘年份，目標組合排名的平均期間亦明列。`source_match_json`保留完整原始CSV列，`source_file`和`source_sha256`指封存研究的來源，不要求組員先看封存檔。

CSV採UTF-8編碼，比例單位為0–1。對應[完整實驗說明](../03_experiment_details.md)與[特徵說明](../04_feature_catalog.md)。

| 檔案 | 查什麼 |
|---|---|
| [yearly_metrics.csv](yearly_metrics.csv) | 2024／2025／2026逐年18列：AUROC、AP、前20%、Accuracy、Precision、Recall、F1 |
| [yearly_coverage.csv](yearly_coverage.csv) | 全部／成熟／缺標籤事件數與事件、標籤日期界線 |
| [complete_year_averages.csv](complete_year_averages.csv) | 完整2024–2025兩年等權平均 |
| [three_period_averages.csv](three_period_averages.csv) | 含2026部分年度的三時段等權平均，未年化 |
| [paired_intervals.csv](paired_intervals.csv) | 嚴格20相對開發期精選32／66的AUROC、AP、前20%增量與95%區間 |
| [metric_intervals.csv](metric_intervals.csv) | 各模型逐年指標95%區間 |
| [feature_sets.json](feature_sets.json) | 技術融資基準66、開發精選32、嚴格20、探索合併32與融合69的完整名單 |
| [feature_catalog.csv](feature_catalog.csv) | 90欄宇宙、家族、原公式、三名單是否選用 |
| [feature_family_counts.csv](feature_family_counts.csv) | 圖2的家族欄位數 |
| [development_yearly_metrics.csv](development_yearly_metrics.csv) | 三名單在2020–2023嚴格切分下的年度分數 |
| [development_averages.csv](development_averages.csv) | 四年開發平均及2021–2023敏感度平均 |
| [ablation_contrasts.csv](ablation_contrasts.csv) | 舊32的開發期消融，逐年與三年平均條件增量 |
| [ablation_intervals.csv](ablation_intervals.csv) | 消融增量的日期區塊95%區間 |
| [ablation_means.csv](ablation_means.csv) | 消融版本的開發期平均分數 |
| [selected_missingness.csv](selected_missingness.csv) | 嚴格20在訓練期與各驗證年的缺值比例 |
| [experiment_metadata.json](experiment_metadata.json) | 模型參數、種子、來源雜湊、搜尋範圍、驗證摘要及週MFI已知問題 |

`yearly_metrics`的`model`：`original66`=技術融資基準66、`legacy32`=開發期精選32、`selected`=嚴格分期20、`first_drop_rule`=跌幅規則、`majority`=訓練期多數類、`always_reversal`=全部猜反轉。特徵名單及開發表的`selected20`亦指嚴格分期20。

`pr_auc`欄實際採average_precision（AP），非梯形PR面積；比例0–1，顯示百分比時乘100。`top20_rate`為分數≥80%分位數的事件反轉率，同分可能多於20%。空值代表不適用／無排序意義，並非0。`auroc_lo/hi`是95%區間界線；`delta_*`為候選減對照。`fold=mean`是年度等權平均，不是合併事件計分。

CSV保留原始數值精度，圖表只四捨五入。消融母體與本輪驗證不同，不直接混比；2024已被先前研究使用，2026部分年度詳見實驗文件。`experiment_metadata.json`的原始路徑是來源紀錄，完整研究已在本機封存；本資料包的可點閱入口均為相對連結。

`model_name_zh`、`feature_set_name_zh`與年度表的`model_name_zh`是模型及特徵組的中文標示；機器ID及原始來源列仍保留，數值沒有改寫。
