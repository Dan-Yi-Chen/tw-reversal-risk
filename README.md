# tw-reversal-risk

**Short-Term Reversal Risk Classification after Uptrends in Taiwan Equities**
(台灣股票上漲趨勢後之短期反轉風險預測)

資料科學專題。目前這個 repo 只有**資料層** —— 把台股上市 / 上櫃 / 創新板的公開行情
乾淨地抓下來,建模的部分還沒開始。

---

> 🆕 **第一次用這個專案？** 直接看 [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md) ——
> 從安裝到拿到資料的逐步流程，每一步都寫了「該看到什麼」。下面是給熟手的速查。

> 📋 **題目定義、分工與時程**：[`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md)（全組共用的正本）。
> 🧭 **接下來做什麼（現在做到哪、每個人的下一步）**：[`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md)。
> 🧰 **組員的起手工具（新特徵有沒有幫助、主模型的 SHAP、LSTM 的輸入序列）**：[`notebooks/danny/README.md`](notebooks/danny/README.md)，都是一個指令。

> 🏷️ **事件、標籤與切資料**：[`docs/LABELS.md`](docs/LABELS.md)。主標籤和 SOTA 標籤都從 `twrisk.labels` 拿，不要自己另外算。門檻、天數、上下線換一換結論變不變：[`docs/LABEL_SENSITIVITY.md`](docs/LABEL_SENSITIVITY.md)（不變）。
> 📏 **評估方式與基準線**：[`docs/EVALUATION.md`](docs/EVALUATION.md)。模型結果一律用 `twrisk.evaluate` 算，跟不用特徵的基準線比。
> 📈 **技術指標特徵**：[`docs/FEATURES.md`](docs/FEATURES.md)。日 K 34 個常見指標、6 個背離特徵、週 K 31 個指標（`twrisk.features.technical_features`），融資融券 10 個（`margin_features`），SOTA 論文用的一目均衡表、Stochastic RSI、CMF、長天期 EMA 9 個（`paper_features`），K 線型態 15 個（陰陽線、吞噬、夜星等，`candle_features`），都是一行算完。
> 🇰🇷 **韓股資料（跟 SOTA 論文在同一個市場比較）**：[`docs/KR_DATA.md`](docs/KR_DATA.md)。`python -m krdata import-data 檔案.zip` 匯入，`from krdata import load_kr_prices` 讀，欄位名跟台股一樣。
> 🏁 **最終測試結果（2024–2026）**：[`docs/FINAL_TEST.md`](docs/FINAL_TEST.md)。🔴 測試期已經用掉，之後的 2024–2026 數字都要註明「測試期已經看過」。
> 🧪 **五種模型同一套流程**：[`docs/MODEL_COMPARISON.md`](docs/MODEL_COMPARISON.md)。邏輯迴歸、LightGBM、隨機森林、XGBoost、CatBoost 差不到可以分辨；模型設定都在 `notebooks/danny/model_zoo.py`，加模型只要加一行。
> 🇰🇷 **跟韓股 SOTA 比**：[`docs/KR_SOTA_COMPARISON.md`](docs/KR_SOTA_COMPARISON.md)（Kang 2025 的三類標籤設定）、[`docs/KR_CHUNG_COMPARISON.md`](docs/KR_CHUNG_COMPARISON.md)（Chung & Kim 2026 的崩跌風險設定；驗證季末上，訓練時處理掉 COVID 季之後，我們的模型贏過單一波動度特徵）。

## 三行開始

```bash
pip install -e ".[dev]"
twdata all --from 2021-09-01 --wait-quota
```

第二行會做完這些事:抓名冊 → 逐交易日抓全市場行情 → 抓除權息 → 抓處置股 →
整理成 parquet → 跑品質檢查。第一次跑大概要**幾個小時**(逐日抓、每次請求間隔 3 秒,
這是政府網站的禮貌,不要調低)。中斷了直接重跑,已經抓過的會自動跳過。

跑完之後:

```python
from twdata import load_prices, load_universe

px  = load_prices(adjust=True)                 # 還原價(全部資料)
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
| `twdata fetch --from 2020-01-01` | 逐交易日抓全市場行情(證交所直連,**備援與交叉驗證**) |
| `twdata fetch-finmind --from 2020-01-01` | 抓日行情(**FinMind,主要來源**) |
| `twdata margin --from 2020-01-01` | 抓融資融券(FinMind) |
| `twdata corp-actions --from 2020-01` | 抓除權息(還原價要用) |
| `twdata disposition --from 2020-01` | 抓處置股 |
| `twdata build` | raw → tidy parquet(含兩來源交叉比對與規格驗證) |
| `twdata doctor` | 品質檢查,有問題回 exit 1 |
| `twdata all --from 2020-01-01` | 以上全部 |
| `twdata sources` | 列出所有已註冊的資料來源與執行順序 |
| `twdata schema` | 重新產生 `docs/SCHEMA.md`(改過 schema.py 之後要跑) |
| `twdata package` | 把 `data/tidy/` 打包成 zip 分享給組員(2019 年起約 100 MB,檔名帶起訖日與指紋) |
| `twdata import-data 檔案.zip` | 匯入組員分享的資料包:先核對指紋,通過才換掉 `data/tidy/`(舊的搬到 `data/tidy_backup_<時間>/`) |
| `twdata fingerprint` | 印出本機資料的指紋 —— **三個人要一樣** |

加 `--force` 會重抓已經存在的檔案。平常不需要。

### 為什麼 `all` 會先跑證交所那條

FinMind 免費方案**不能按日期查全市場**,只能逐檔查 —— 而逐檔查就需要一份代號清單。
如果那份清單是「今天還在市的股票」,**存活者偏誤就整個回來了**。
所以 `all` 先用證交所的逐日快照建出「哪些代號在哪些日子存在過」(含已下市),
再拿那份清單去 FinMind 抓。順序不能顛倒。

### FinMind 額度(實測數字)

| | 每小時請求上限 |
|---|---|
| 匿名(不設 token) | **約 300 次** |
| 免費 token | **600 次** |

全市場五年 = 2,000 檔 × (價格 + 融資) = **4,000 次請求**,所以用免費 token 也要撞約 7 次額度。
**加 `--wait-quota` 就不用你顧**:

```bash
twdata all --from 2021-09-01 --wait-quota
```

它撞到上限會自己等一小時再從斷點續抓,總共約 7 小時,掛著跑就好。
不加這個旗標的話會乾淨停下並告訴你怎麼重跑。

免費 token 在 [finmindtrade.com](https://finmindtrade.com) 註冊,設成環境變數:

```powershell
setx FINMIND_TOKEN "你的token"    # 設完要重開終端機
```

🔴 token 不要寫進程式碼也不要 commit,只走環境變數。

---

## 🔴 讀資料一律走 `load_prices()`

不要自己 `pd.read_parquet('data/tidy/prices_2024.parquet')`。
直接讀到的是**未還原**的原始價,而且沒有濾掉興櫃時期、沒有套處置旗標。

這不是潔癖。之前有專案就是因為各處自己讀檔,同一份資料在不同腳本裡有不同的清洗程度,
兩張圖對不起來追了很久才發現。**一個入口,一種清洗。**

---

## 資料本身的坑

👉 **開始分析之前請先讀 [`docs/DATA_HAZARDS.md`](docs/DATA_HAZARDS.md)。**

裡面是十三條台股資料最常見的錯誤(其中後三條是本專案自己交叉比對量出來的)——
存活者偏誤、除權息沒還原、成交量單位差 1000 倍、停牌股被前值填充、
處置股公告的結束日不是真的結束日、拿「代號 名稱」當鍵…… 以及本專案分別怎麼處理。

共同特徵是**出錯之後數字看起來完全正常**,不會丟例外。
其中幾個會讓回測報酬嚴重虛高。

`twdata doctor` 把其中八項做成自動檢查,每次 build 完跑一次。

### 已知做不到的事(誠實邊界)

- **成交量含盤外成交**(鉅額、定價等),少數日子的量會比一般交易大很多。價格不受影響,
  做量能特徵時要知道(見 DATA_HAZARDS 第 4 條)。
- **處置的實際結束日不精確**(交易所不回頭改寫公告)。欄位叫 `disp_announced` 就是這個意思。
- **只收普通股**(4 位數字代號,含創新板)。ETF / 權證 / 存託憑證預設不抓,
  要的話 `twdata fetch --keep-all`,但檔案會大十倍。
- **2020 年以前沒測過**。更早的年份 TWSE 的回應格式會變,`--from 2015-01-01` 可能要改解析。

---

## 資料來源

全部免費、不需付費方案、不需繞過任何限制:

| 用途 | 來源 | 端點 / 套件 |
|---|---|---|
| **日開高低收量(主)** | FinMind v2.0.10 | `taiwan_stock_daily` |
| **融資融券** | FinMind | `taiwan_stock_margin_purchase_short_sale` |
| 日行情(備援/交叉驗證) | TWSE | `twse.com.tw/rwd/zh/afterTrading/MI_INDEX` |
| 日行情(備援/交叉驗證) | TPEx | `tpex.org.tw/www/zh-tw/afterTrading/otc` |
| 名冊 / 上市日 / 創新板 | TWSE | `isin.twse.com.tw/isin/C_public.jsp` |
| 除權息(上市) | TWSE | `twse.com.tw/rwd/zh/exRight/TWT49U` |
| 除權息(上櫃) | TPEx | `tpex.org.tw/www/zh-tw/bulletin/exDailyQ` |
| 處置股 | TWSE | `twse.com.tw/rwd/zh/announcement/punish` |

FinMind 本身也是彙整自證交所與櫃買,所以兩條路最終指向同一批公開資料 ——
這正是拿它們互相驗證有意義的原因。

### 正式文件可以這樣寫

> 本研究之股價資料以 FinMind(開源台灣金融資料 API,Python 套件 v2.0.10,
> https://github.com/FinMind/FinMind ,擷取日期 2026-09-22)為主要來源,
> 取得上市與上櫃個股之日頻開高低收與成交量,並輔以融資融券餘額。
> FinMind 本身彙整自臺灣證券交易所與證券櫃檯買賣中心之公開資料。
> 為補足其免費方案未涵蓋之項目,另自臺灣證券交易所股份有限公司(TWSE)與
> 財團法人中華民國證券櫃檯買賣中心(Taipei Exchange, TPEx)直接擷取每日收盤行情、
> 除權除息計算結果表、處置有價證券公告與證券國際辨識號碼名冊,並以兩來源交叉驗證。

⚠️ 請**不要**把請求間隔調低或改成平行抓取。這是政府網站與免費 API,
被擋掉是整組人一起沒資料。

---

## 協作

👉 **動手改之前請讀 [`CONTRIBUTING.md`](CONTRIBUTING.md)。** 裡面有環境設定、資料夾約定、
命名規則,以及**新增一個資料來源的三步驟**(改 schema → 寫模組 → 註冊,不用動 build 和 cli)。

```bash
pip install -e ".[dev]"
pytest
```

三個東西讓三個人不會各做各的:

| 機制 | 在哪 | 管什麼 |
|---|---|---|
| **規格唯一正本** | `src/twdata/schema.py` | 所有表的欄位、型別、單位。`build` 會驗證,不合格不寫出 |
| **來源註冊表** | `src/twdata/registry.py` | 加來源只要加一筆,`build`/`cli`/`all` 自動認得 |
| **CI** | `.github/workflows/ci.yml` | 每次 push 跑測試 + 檢查 `docs/SCHEMA.md` 有沒有跟 `schema.py` 同步 |

欄位規格看 [`docs/SCHEMA.md`](docs/SCHEMA.md)(自動產生,別手改)。
`src/twdata/` 每個檔案的檔頭都寫了「這個模組在防什麼坑」,改之前先讀。
