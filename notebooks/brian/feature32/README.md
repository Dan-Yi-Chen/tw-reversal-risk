# 開發期精選32欄：使用入口

特徵組識別碼：`faa47d6003b90ba`。輸出為`code`、`date`與固定順序的32欄，不包含標籤。程式與計算依賴均在此目錄，獨立於`_archive`、Danny目錄及研究快取。

## 從原始資料產生特徵

以下指令從repo根目錄執行，建議使用Python3.12的獨立環境：

```powershell
python -m pip install -r notebooks/brian/feature32/requirements.txt
python notebooks/brian/feature32/build.py --data-dir "D:\數據科學專題\ref\twdata_tidy_2019-01-02_2026-09-22_9a226b0775d6" --end 2026-09-22
```

`--data-dir`改為各自的tidy資料目錄。必要檔案為`prices_YYYY.parquet`、`universe.parquet`、`corp_actions.parquet`與`margin.parquet`；`disposition.parquet`為選用。沿用還原價、普通股與當日上市櫃篩選。原資料唯讀，預設輸出在`feature32/outputs/selected32.parquet`，同時產生執行資訊JSON，均不納入Git。

指定輸出期間及股票的範例：

```powershell
python notebooks/brian/feature32/build.py --data-dir "D:\path\to\tidy" --end 2026-09-22 --event-start 2024-01-01 --codes 2330 2317 --output notebooks/brian/feature32/outputs/selected32_subset.parquet
```

`--codes`與`--event-start`只篩選最終輸出，市場情境仍使用完整市場。歷史預設從2019開始；改變起點會影響EMA初始化、週指標暖機與結果，不能直接視為同一實驗。

## Python介面

從repo根目錄的Python／Notebook：

```python
from notebooks.brian.feature32 import load_prices, build_features, feature_matrix, FEATURES

px = load_prices(r"D:\path\to\tidy", "2019-01-01", "2026-09-22",
                 adjust=True, with_margin=True)
features = build_features(px)  # code/date +32，預設偵測急漲後首跌事件
X = feature_matrix(features)   # 僅32欄，固定順序，NaN保留

# 已有同定義的事件名單可傳入；events僅需code/date，不需要y。
# features = build_features(px, events=events[["code", "date"]])
```

已有完整工程特徵表時，直接使用`feature_matrix(table)`選取32欄。`FEATURES`為明確名單，禁止以全部數值欄自動組成模型輸入。

## 計算範圍與時間

- 日K、週K與融資券26欄沿用凍結來源；週K使用過往完整週與本週截至當日的資料。
- 急漲加速度、效率及金額集中度使用D之前五期急漲；市場情境使用D當日全市場有效報酬，每項至少30檔。
- 每一期為各股有效報價列。價格缺值不補成交易日；暖機與原始缺資料保留NaN。
- 預測需等待D當日行情、成交金額／量及融資券資訊全部公布，不能當作D開盤前或收盤即刻可用。
- `build_features`輸入必須是經一致清洗的全市場還原行情，不能先限縮到事件股票；直接傳入DataFrame時由呼叫端維持此資料範圍。

## 名單、模型與驗證

[spec.json](spec.json)載明32欄順序、原LightGBM參數／三種子與訓練界線；[features.csv](features.csv)提供全部中文名稱及公式。模型與標籤仍使用專題共用流程，將`X`作為輸入；LightGBM可保留NaN，其他模型的補值／標準化只可用訓練資料估計。原訓練範圍為2019–2023事件且`label_end < 2024-01-01`，共14,801筆，不能只按事件年份切分。

目前實測最佳結論與2024–2026指標見[研究結論](../README.md)。本套件不包含模型權重、原始行情、標籤與研究產生的大型特徵表；未重新搜尋、訓練或調整欄位。

`w_mfi_14`保留研究原公式的持平浮點敏感性，細節見[實驗說明](../team/03_experiment_details.md)。與研究相同資料及版本的逐欄核對結果載於[verification.json](verification.json)，來源與檔案雜湊載於[provenance.json](provenance.json)。

## 套件完整性檢查

以下檢查只需要Python標準函式庫，不讀取行情資料：

```powershell
python notebooks/brian/feature32/check_package.py
```

會核對32欄順序、定義表、來源與交付檔案SHA256，以及已完成的凍結數值比對摘要。
