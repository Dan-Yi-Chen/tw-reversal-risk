# 外部市場資料（指數、VIX、黃金、油價、匯率、美債）

老師希望考慮外部資料：大盤、別的市場、恐慌指數、商品、利率。這些都放在台股資料包裡的 `market` 表，
跟股價用同一個指紋，三個人拿到的一定是同一份。程式在 `src/twdata/market.py`。

**研究結果**（加進模型有沒有用、大盤波動跟反轉的關係、扣掉大盤之後還在不在）在 [`MARKET_CHECK.md`](MARKET_CHECK.md)；9 個外部特徵的共用函式是 `twrisk.features.market_features`（已經用 `usable_from` 對齊好）。

## 怎麼用

```python
from twdata import load_market, market_asof

mk = load_market()                                    # 長表：series, date, open, high, low, close, usable_from, unit, source
ctx = market_asof(lab["date"], ["VIX", "SP500", "TAIEX"])   # 每個台股日期「那天收盤後已經知道」的最新值
lab = lab.merge(ctx, left_on="date", right_index=True, how="left")
```

## 合併一律用 `usable_from`，不要用 `date`（重要）

我們在台股 D 日收盤後（融資融券公布後）預測。那時候：

| | 收盤時間（台灣時間） | 台股 D 日可以用到 |
|---|---|---|
| 台股指數 | 13:30 | D 日 |
| 韓股指數 | 14:30 | D 日 |
| 美股指數、VIX、黃金、油價、匯率、美債 | **隔天** 04:00～05:15 | **D−1 日（含）以前** |

`usable_from` 就是「台股哪一天收盤後可以用這個值」：台股、韓股 = `date`，其他 = `date + 1 天`。
拿 `date` 直接合併，美國那幾欄等於偷看了台股收盤後一整晚的美股，回測會變好看、上線就沒了。
`market_asof` 已經照 `usable_from` 對好；某個市場超過 10 天沒有新值（長假、停止發布）就給空值，不拿舊值充數。

`doctor` 會檢查 `usable_from` 有沒有照規則，以及加權指數、櫃買指數的交易日跟股價表**一天不差**
（例如颱風假：股價表沒有那天，指數也不能有）。

## 序列

| 序列 | 內容 | 單位 | 來源 | 交叉比對 |
|---|---|---|---|---|
| TAIEX | 加權指數 | 點 | FinMind（彙整自證交所） | 證交所官方歷史（開高低收） |
| TPEX | 櫃買指數 | 點 | FinMind（彙整自櫃買中心） | — |
| KOSPI、KOSDAQ | 韓國綜合指數、KOSDAQ 指數 | 點 | Naver 金融（跟韓股資料包同一個來源） | Yahoo |
| SP500、NASDAQ、SOX | S&P 500、那斯達克綜合、費城半導體 | 點 | FinMind（美股資料） | FRED（S&P 500 只有近一年、那斯達克全部） |
| VIX | 恐慌指數 | 點 | Cboe 官方歷史檔 | FinMind、FRED |
| GOLD | 黃金現貨 | 美元／盎司 | FinMind（GoldPrice） | GLD ETF 每日漲跌 |
| WTI、BRENT | 原油現貨 | 美元／桶 | FRED（資料來自美國能源資訊署 EIA） | — |
| USDTWD | 美元兌新台幣（紐約中午買入匯率） | 新台幣／美元 | FRED（聯準會 H.10） | — |
| UST10Y | 美國 10 年期公債殖利率 | % | FRED（美國財政部） | — |

- 長表裡每個序列單位不一樣，所以單位放在 `unit` 欄，不在欄名裡。
- 只有收盤的序列（油價、匯率、美債、黃金），開高低是空值。
- **WTI 在 2020-04-20 是 −36.98，是真的**（期貨轉倉那天），不是錯值。
- 油價、匯率、美債由 FRED 發布，會晚幾天；資料最後幾天比股價早結束是正常的。

## 整理時修了什麼（`twdata build`）

| 問題 | 怎麼修 |
|---|---|
| FRED 假日那天是 `.` | 那天沒有值（刪掉），不是 0 |
| GoldPrice 在美股休市日也有一筆（就是前一天的值） | 只留美股交易日，不然就是前值填充（DATA_HAZARDS 第 5 條） |
| 開高低收對不起來（最高比收盤低之類） | 開高低改成空值、收盤留著 |
| 同一天兩筆、收盤 ≤ 0（WTI 例外） | 直接擋下來，build 失敗 |

## 交叉比對結果

（`twdata build` 會重算，結果寫在 `data/_meta/market_cross_check.json`。下面是建資料包那次的結果。）

資料包 `e0d7b104ee98`（2016-01-04 ～ 2026-11-16，2026-11-17 建）：

| 比對 | 共同天數 | 結果 | 說明 |
|---|---:|---|---|
| 加權指數：FinMind vs 證交所 MI_5MINS_HIST | 2,647 | 開高低收逐日一樣（最大差 0） | 交易日也一天不差 |
| VIX：Cboe vs FRED VIXCLS | 2,766 | 逐日一樣 | 主來源是 Cboe |
| VIX：Cboe vs FinMind ^VIX | 2,734 | 3 天超過容許差 | 最大差 2.61（2026-02-06）是 FinMind 的值錯；所以不用 FinMind 當 VIX 的主來源 |
| S&P 500：FinMind vs FRED | 251 | 逐日一樣 | FRED 只給最近一年，只能比這段 |
| 那斯達克：FinMind vs FRED NASDAQCOM | 2,733 | 45 天超過容許差 | 集中在 FRED 自己的兩段位移（2019-04-25～29、2023-08-04～10，差 17 點左右）；主來源維持 FinMind |
| 黃金：GLD vs IAU（兩檔追蹤金價的 ETF，比日報酬） | 2,734 | 報酬相關 0.998、同方向 96.6% | 期貨 GC=F 日期會錯位，不拿來比 |
| KOSPI：Naver vs Yahoo | 2,661 | 2 天超過容許差 | 2021-04-23、05-06：Yahoo 的最高價比收盤還低（少了收盤競價）；Naver 跟韓股資料包同來源 |
| KOSDAQ：Naver vs Yahoo | 2,661 | 逐日一樣（最大差 0.0001） | |
