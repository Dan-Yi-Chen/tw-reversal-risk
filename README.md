# tw-reversal-risk

**Short-Term Reversal Risk Classification after Uptrends in Taiwan Equities**
(台灣股票上漲趨勢後之短期反轉風險預測)

資料科學專題。目前這個 repo 只有**資料層** —— 把台股上市 / 上櫃 / 創新板的公開行情
乾淨地抓下來,建模的部分還沒開始。

---

## 三行開始

```bash
pip install -e .
twdata all --from 2020-01-01
```

第二行會做完這些事:抓名冊 → 逐交易日抓全市場行情 → 抓除權息 → 抓處置股 →
整理成 parquet → 跑品質檢查。第一次跑大概要**幾個小時**(逐日抓、每次請求間隔 3 秒,
這是政府網站的禮貌,不要調低)。中斷了直接重跑,已經抓過的會自動跳過。

跑完之後:

```python
from twdata import load_prices, load_universe

px  = load_prices("2020-01-01", adjust=True)   # 還原價
uni = load_universe()                          # 名冊(含上市日、創新板旗標)

px.head()
#        date  code market   open   high  ...  volume_shares  adj_close  disp_announced
# 2020-01-02  1101   TWSE  42.50  42.85  ...       12345678      38.21           False
```

---

## 資料放哪裡

全部在 repo 根目錄的 `data/`(已經在 `.gitignore` 裡,**不會推上 GitHub**)。
想放別的地方(例如外接硬碟)就設環境變數:

```bash
export TWDATA_HOME=/path/to/shared/twdata      # Windows: $env:TWDATA_HOME="D:\twdata"
```

```
data/
├── raw/        ← 抓下來原樣存,**不可變**,只新增不修改
│   ├── twse_daily/2026/2026-09-15.json.gz     一天一個檔
│   ├── tpex_daily/…
│   ├── isin/       名冊快照(帶日期,append-only)
│   ├── corp_actions/   除權息(逐月)
│   └── disposition/    處置股(逐季)
├── tidy/       ← 由 raw 重建的 parquet,**砍掉重跑就好**
│   ├── prices_2020.parquet … prices_2026.parquet
│   ├── universe.parquet
│   ├── corp_actions.parquet
│   └── disposition.parquet
└── _meta/
```

分兩層的原因:抓資料很慢而且會被網站擋,所以抓到的東西要當成**一次性資源**存好;
清洗邏輯一定會改,所以清洗結果要能隨時砍掉重來。
**任何清洗都寫在 `build.py`,不要回頭去改 raw。**

---

## 指令

| 指令 | 做什麼 |
|---|---|
| `twdata universe` | 抓上市/上櫃名冊(含上市日、創新板判別) |
| `twdata fetch --from 2020-01-01` | 逐交易日抓全市場行情 |
| `twdata corp-actions --from 2020-01` | 抓除權息(還原價要用) |
| `twdata disposition --from 2020-01` | 抓處置股 |
| `twdata build` | raw → tidy parquet |
| `twdata doctor` | 品質檢查,有問題回 exit 1 |
| `twdata all --from 2020-01-01` | 以上全部 |

加 `--force` 會重抓已經存在的檔案。平常不需要。

---

## 🔴 讀資料一律走 `load_prices()`

不要自己 `pd.read_parquet('data/tidy/prices_2024.parquet')`。
直接讀到的是**未還原**的原始價,而且沒有套上市日與處置旗標。

這不是潔癖。之前有專案就是因為各處自己讀檔,同一份資料在不同腳本裡有不同的清洗程度,
兩張圖對不起來追了很久才發現。**一個入口,一種清洗。**

---

## 資料本身的坑

👉 **開始分析之前請先讀 [`docs/DATA_HAZARDS.md`](docs/DATA_HAZARDS.md)。**

裡面是十個在另一個正式運作的台股系統上真的發生過的資料錯誤 ——
存活者偏誤、除權息沒還原、成交量單位差 1000 倍、停牌股被前值填充、
處置股公告的結束日不是真的結束日、拿「代號 名稱」當鍵…… 以及本專案分別怎麼處理。

共同特徵是**出錯之後數字看起來完全正常**,不會丟例外。
其中幾個讓別人的策略年化虛報了 14 個百分點。

`twdata doctor` 把其中八項做成自動檢查,每次 build 完跑一次。

### 已知做不到的事(誠實邊界)

- **減資 / 面額變更沒有自動還原**。除權息表裡沒有這類事件。
  `doctor` 會把「無法用除權息解釋的隔夜跳空」列出來,那些 (代號, 日期) 建議排除。
- **處置的實際結束日不精確**(交易所不回頭改寫公告)。欄位叫 `disp_announced` 就是這個意思。
- **只收普通股**(4 位數字代號,含創新板)。ETF / 權證 / 存託憑證預設不抓,
  要的話 `twdata fetch --keep-all`,但檔案會大十倍。
- **2020 年以前沒測過**。更早的年份 TWSE 的回應格式會變,`--from 2015-01-01` 可能要改解析。

---

## 資料來源

全部是官方公開端點,免費、不需要 API key、也不需要爬蟲繞過任何東西:

| 用途 | 端點 |
|---|---|
| 上市日行情 | `twse.com.tw/rwd/zh/afterTrading/MI_INDEX` |
| 上櫃日行情 | `tpex.org.tw/www/zh-tw/afterTrading/otc` |
| 名冊 / 上市日 / 創新板 | `isin.twse.com.tw/isin/C_public.jsp` |
| 除權息(上市) | `twse.com.tw/rwd/zh/exRight/TWT49U` |
| 除權息(上櫃) | `tpex.org.tw/www/zh-tw/bulletin/exDailyQ` |
| 處置股 | `twse.com.tw/rwd/zh/announcement/punish` |

⚠️ 請**不要**把請求間隔調低或改成平行抓取。這是政府網站,被擋掉是整組人一起沒資料。

---

## 開發

```bash
pip install -e ".[dev]"
pytest
```

`src/twdata/` 裡每個檔案的檔頭都寫了「這個模組在防什麼坑」,改之前先讀。
