# 最終特徵與 SOTA 比較

[研究結論與完整表格](results.md) · [採用的34欄順序與公式](selected_columns.csv) · [模型使用的欄位](benchmark_features.json)

本輪參照 progress 簡報標示第29頁。正式 SOTA 為 [5] Kang 的 XGBoost／LSTM。[1]、[4]、[6] 提供 baseline 方法的依據。[2]、[3] 用於解釋量價與市場資料的取捨。

## 產生34欄

在 Python 3.12 環境中從 Brian 目錄執行。輸入為依專題定義整理、還原並合併融資的全市場日資料，以及含 date、taiex_close 的 TWSE 加權指數日資料。

~~~python
import pandas as pd
from feature32 import load_prices
from sota_review.selected_features import build_selected_features

quotes = load_prices("path/to/tidy", "2019-01-01", "2026-09-22",
                     adjust=True, with_margin=True)
taiex = pd.read_parquet("path/to/taiex_daily.parquet")
features = build_selected_features(quotes, taiex)
X = features.drop(columns=["code", "date"])
~~~

可向 events 傳入 code、date 兩欄。未指定時沿用原套件的首跌事件定義。需保有全市場以計算橫斷面資訊，並保留預測日前的歷史。資料取得時點沿用專題的日資料與融資盤後發布。新增的相關係數截至上一筆個股有效報價，大盤距高點截至前一個證交所交易日。保留暖機缺值供樹模型處理。

## 重跑研究

安裝 [requirements.txt](requirements.txt)。若從 CPU 專用索引安裝 PyTorch，可執行以下命令。

~~~powershell
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
~~~

台股價格、事件、標籤及外部特徵來自本機 _archive/workspace/artifacts/proposal_2019_2023_v1/ 與 _archive/external_features_v1/。檔案雜湊與資料量見 [plan.json](plan.json)、[comparison_cohorts.json](comparison_cohorts.json) 和 [selected_feature_verification.json](selected_feature_verification.json)。

~~~powershell
python -m sota_review.select_features
python -m sota_review.prepare_comparison
python -m sota_review.augment_comparison
python -m sota_review.train_lstm
python -m sota_review.benchmark
python -m sota_review.benchmark --aggregate
python -m sota_review.verify
~~~

逐股逐日的 Kang 任務沿用 [Danny 的樣本與評估函式](../../danny/kr_vs_sota.py) 和共用 [KANG_KIM 標籤](../../../src/twrisk/labels.py)。增補步驟把34欄的兩項 TAIEX 特徵接到配對樣本並逐筆核對。

逐筆資料、序列、權重與大型快取位於 Git 忽略的 _archive/feature_sota_review/。
