# 簡報引用的來源證據

`feature_source_7ccd418/` 是實驗用凍結來源的唯讀副本：61個Python檔、必要的專案設定及本簡報引用的原始研究文件。每個檔案皆逐byte比對本機Git物件 `7ccd4183a3389250d1ac8f0377aae7d7eaf37cd2`，SHA256見 `source_snapshot_manifest.json`。這不是目前main的副本，也不是已推送的分析commit。

- `market_volatility_summary.csv`：新版第44頁右側四列描述性統計，逐值摘自快照 `docs/MARKET_CHECK.md`，獨立於XGBoost模型。
- `reviewer_checklist_v6_225.md`：組員提供的原始修改清單，也是Danny硬體／套件版本、十年包擷取日期的提供來源；Danny環境並未在此重新實測。
- `feature_source_7ccd418/docs/REPORT_KIT.md`：資料集統計及原66欄研究背景；不能將其中LGB66結果當作新版XGB225結果。
- `feature_source_7ccd418/docs/KR_CHUNG_COMPARISON.md`：舊韓國10個測試季的0.791定義；新版論文比較已改用本包臺灣實驗。

原文件依原樣保存，內文相對連結指向原repo布局，並未複製全部舊圖與tests；本簡報直接引用的文件、數值與程式已包含。重現模型時可把 `TWR_SOURCE` 或 `reproduce_new_run.py --source` 指向此 `feature_source_7ccd418` 目錄，讀取另行取得的同指紋資料包。不要在來源快照中開發新功能。

GitHub連線工具回覆404，Git CLI因缺少登入憑證無法查詢遠端最新分支；因此此次可確認的是本機Git物件、實際資料／預測與待提交檔案，不宣稱已驗證遠端main或完成push。
