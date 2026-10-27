# 技術指標特徵

常見的技術分析指標,22 個欄位,全部由 `twrisk.features.technical_features` 產生。
**不要在自己的 notebook 另外算一份**,不然大家的結果對不起來。

## 怎麼用

```python
from twdata import load_prices
from twrisk.labels import find_events, make_labels, MAIN
from twrisk.features import technical_features

px = load_prices(adjust=True)
lab = make_labels(px, MAIN, at=find_events(px))
data = lab.merge(technical_features(px), on=["code", "date"], how="left")   # 每個事件一列,加上 22 個特徵
```

全部資料算一次約 10 秒。

## 規則

- **不會用到未來**:每一列只用到那一天收盤為止的資料。事件的 `date` 是做預測的那一天(第一根下跌那天收盤後),
  直接用 `(code, date)` 合併就對了。
- **價格用還原價**(`adj_*`):除權息、減資、股票分割都已處理。
- **量能用成交金額**(`turnover_twd`),不用股數:股票分割(面額變更)會讓股數一次變 10 倍,金額不會。
- **沒有價格的日子不算一天**(只有零股成交的日子),跟標籤的算法一樣。
- **回看天數不夠就是空值,不補值**。開發期的事件裡,60 天類的特徵(`ma_gap_60`、`high_gap_60`)約 4.5% 是空值,
  多半是上市不到 60 個交易日的股票。樹模型可以直接吃空值;邏輯迴歸要先補(例如用訓練期的中位數)。

## 欄位

| 欄位 | 指標 | 公式 |
|---|---|---|
| `ret_1` | 報酬率 | close / close[1 天前] − 1 |
| `ret_5` | 報酬率 | close / close[5 天前] − 1 |
| `ret_10` | 報酬率 | close / close[10 天前] − 1 |
| `ret_20` | 報酬率 | close / close[20 天前] − 1 |
| `ma_gap_5` | 均線乖離 | close / MA5 − 1 |
| `ma_gap_20` | 均線乖離 | close / MA20 − 1 |
| `ma_gap_60` | 均線乖離 | close / MA60 − 1 |
| `rsi_14` | RSI | Wilder 平滑:100 − 100 / (1 + 平均漲幅 / 平均跌幅),14 天;都沒跌是 100、都沒動是 50 |
| `macd` | MACD | (EMA12 − EMA26) / close |
| `macd_signal` | MACD | MACD 的 EMA9(同樣除以 close) |
| `macd_hist` | MACD | macd − macd_signal |
| `kd_k` | KD | RSV9 = (close − 9 天最低) / (9 天最高 − 9 天最低) × 100;K = 2/3 × 前一天 K + 1/3 × RSV |
| `kd_d` | KD | D = 2/3 × 前一天 D + 1/3 × K |
| `williams_r_14` | 威廉指標 | (14 天最高 − close) / (14 天最高 − 14 天最低) × (−100) |
| `bb_pct_b` | 布林通道 | (close − 下軌) / (上軌 − 下軌),20 天、2 倍標準差 |
| `bb_width` | 布林通道 | (上軌 − 下軌) / 中軌 |
| `atr_14` | ATR | 真實區間的 Wilder 平均(14 天)/ close |
| `volatility_20` | 歷史波動度 | 近 20 天日對數報酬的標準差 |
| `cci_20` | CCI | (典型價 − 20 天平均) / (0.015 × 20 天平均絕對偏差),典型價 = (high + low + close) / 3 |
| `turnover_ratio_5` | 量比 | 成交金額 / 前 5 天平均成交金額 |
| `turnover_ratio_20` | 量比 | 成交金額 / 前 20 天平均成交金額 |
| `high_gap_60` | 離前高 | close / 60 天最高價 − 1 |

MACD、ATR 除以收盤價,是為了讓高價股和低價股可以放在一起比。

## 初步檢查(2019–2023 開發期,2024 年以後沒有看)

用 `twrisk.evaluate` 的三輪驗證(2021、2022、2023),AUROC:

| | 2021 | 2022 | 2023 | 平均 |
|---|---:|---:|---:|---:|
| 不用特徵的基準線(最好的一條) | 0.523 | 0.495 | 0.512 | 0.510 |
| 每個特徵單獨看(22 個) | | | | 0.48 ~ 0.52 |
| 22 個一起,邏輯迴歸 | 0.552 | 0.532 | 0.533 | 0.539 |
| 22 個一起,梯度提升樹 | 0.528 | 0.535 | 0.528 | 0.530 |

- 單一指標幾乎看不出方向,而且有些指標的方向會隨年份反過來(例如 `ret_20` 在 2022 年有用、2023 年相反)。
- 22 個一起放進模型,三年都贏過基準線,但幅度不大(約 +0.03)。常見技術指標有一點訊號、但很弱。
- SOTA 標籤(三類,one-vs-rest 平均):邏輯迴歸 0.617,基準線 0.555。
- 模型沒有調參(邏輯迴歸 C = 0.1、樹 300 棵),只是確認特徵接得上、有沒有訊號。這個檢查用了 scikit-learn,它還不是專案的相依套件。
