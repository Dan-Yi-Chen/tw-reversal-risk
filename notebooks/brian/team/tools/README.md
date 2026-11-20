# 圖表與資料包維護

研究文件：[研究結論](../../README.md)、[研究結果報告](../05_research_story.md)。

## 重生圖表

三張圖只使用`team/data/`的已凍結數值與名單，不需要原始台股資料、模型權重或封存Notebook。需Python 3.10+與中文字型（微軟正黑體或Noto Sans CJK TC）。從repo根目錄：

```powershell
python -m pip install -r notebooks/brian/team/tools/requirements.txt
python notebooks/brian/team/tools/make_charts.py
python notebooks/brian/team/tools/check_bundle.py
```

PNG供閱讀／簡報，SVG供放大。圖00說明全程，圖02逐一列出開發期精選32的中文與程式欄位，圖01是最新固定模型驗證。每張圖底部有細節檔案位置。

圖表或資料修訂完成後，以`check_bundle.py --write-manifest`更新[交付SHA256清單](../MANIFEST.json)。一般核對使用無參數模式，驗證現有檔案與清單的一致性。

## 本機封存與Git

原始研究的程式、14份Notebook、歷次報告、模型與快取完整保留於Brian的`_archive/workspace/`；上一版閱讀包另保留在`_archive/editorial/before_rewrite/`。二者均被Git忽略。研究程式還原方式載於本機`_archive/README.md`。

目前Git保留研究閱讀包與[32欄使用套件](../../feature32/README.md)。舊研究的暫存新增項目已移出暫存區；`team/data/`的必要CSV／JSON已明確解除repo層級的`data/`忽略規則。未執行commit或push。

從repo根目錄檢查並暫存這次整理：

```powershell
git add -A -- notebooks/brian
git diff --cached --stat -- notebooks/brian
```

產生的Parquet／CSV僅輸出至`feature32/outputs/`，該目錄保持忽略。Danny及其他組員目錄保持不變。
