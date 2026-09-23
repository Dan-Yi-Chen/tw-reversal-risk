# 協作規範

三個人同時改一個 repo,最怕的不是衝突,是**兩個人對同一件事有不同假設**而沒發現。
這份文件就是把那些假設寫死。

---

## 環境(每個人只做一次)

```bash
git clone https://github.com/Dan-Yi-Chen/tw-reversal-risk.git
cd tw-reversal-risk
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest                          # 應該全過
```

FinMind 免費 token(拉高請求額度,強烈建議):

```powershell
setx FINMIND_TOKEN "你的token"   # 設完要重開終端機
```

> 🔴 **token 不要寫進程式碼、不要 commit。** 只走環境變數。
> `.gitignore` 已經擋掉 `.env`,但最保險的是根本不要建那個檔。

---

## 資料夾約定

| 路徑 | 誰寫 | 可不可以砍 |
|---|---|---|
| `data/raw/` | 只有 `fetch` 系列 | ❌ **不要砍** —— 重抓要好幾小時 |
| `data/tidy/` | 只有 `build` | ✅ 隨時可砍,`twdata build` 重生 |

**任何清洗邏輯都寫在 `build`,不要回頭改 `raw`。**
raw 是「當時交易所給我們什麼」的歷史紀錄,改了就失去對照基準。

`data/` 整個在 `.gitignore` 裡,**不會進版控**。每個人自己跑 `twdata all` 產生。
要共用資料就設 `TWDATA_HOME` 指到共用磁碟。

---

## 📐 規格只有一個正本

**所有 tidy 表的欄位、型別、單位定義在 `src/twdata/schema.py`。**

改欄位 = 改那個檔,然後跑 `twdata schema` 同步 `docs/SCHEMA.md`。
CI 會檢查兩者一致,不一致就擋下來。

不要在自己的 build 函式裡另外定義欄位,也不要手改 `docs/SCHEMA.md`。

### 三條命名規則

1. **單位寫進欄名**:`volume_shares` 不是 `volume`、`turnover_twd` 不是 `amount`。
   台股最經典的資料事故就是成交量「股 / 張」差 1000 倍而沒人發現 ——
   欄名裡寫著單位就不會誤用。
2. **代號一律 `code`,字串,只有代號**。不要 `stock_id`,更不要 `"2330 台積電"` 這種複合鍵。
3. **日期一律 `date`(`datetime64[ns]`)**。除權息事件表例外叫 `ex_date`。

---

## 🔌 新增一個資料來源

例如要加「三大法人買賣超」。三個步驟,不需要動 `build.py` 也不需要動 `cli.py`:

**1. `schema.py` 定義規格**

```python
INSTITUTIONAL = Table(
    "institutional", ("code", "date"),
    (Column("code", "object", "", "證券代號"),
     Column("date", "datetime64[ns]", "", "日期"),
     Column("foreign_net", "float64", "股", "外資買賣超")),
    "三大法人買賣超",
)
ALL_TABLES = {t.name: t for t in (..., INSTITUTIONAL)}
```

**2. 寫模組 `src/twdata/institutional.py`**,只要兩個函式:

```python
def fetch_range(start, end, *, force=False, log=print) -> dict:  ...   # 抓 → 寫 data/raw/
def build_institutional() -> pd.DataFrame:                       ...   # raw → DataFrame
```

**3. `registry.py` 加一筆**

```python
Source("institutional", "三大法人買賣超", schema.INSTITUTIONAL,
       institutional.build_institutional, institutional.fetch_range, order=35),
```

完成。`twdata institutional`、`twdata all`、`twdata build` 都會自動認得。

### 來源模組的硬性約定

* **`fetch` 只寫 `data/raw/`,`build` 只讀 `data/raw/`。build 不可以連網。**
  這樣才能砍掉 tidy 重跑而不用重抓。
* **`fetch` 要可續跑**:已抓過的跳過,中斷再跑不重抓也不漏。
* 🔴 **抓不到要丟例外,不要回空表。** 「沒有資料」和「抓失敗」必須分得出來。
  靜默退回是本專案的第 9 條資料地雷 —— 曾經有端點下線後回 HTTP 200 + 一個 404 網頁。
* **原子寫入**:用 `net.write_atomic` / `net.save_gz_json`,不要 `open().write()`。
  中途斷掉會留下半個 gzip 檔,讀起來像壞資料而不是缺資料,超難除錯。
* **禮貌**:請求之間要 sleep,不要平行。政府網站與免費 API,被擋是三個人一起沒資料。

---

## 讀資料

```python
from twdata import load_prices, load_universe, load_margin

px = load_prices("2021-01-01", adjust=True, with_margin=True)
```

🔴 **不要自己 `pd.read_parquet('data/tidy/...')`。**
直接讀到的是未還原價,而且沒有套上市日與處置旗標。
之前有專案就是各處自己讀檔,同一份資料在不同腳本裡有不同的清洗程度,
兩張圖對不起來追了很久。**一個入口,一種清洗。**

### 存活者偏誤:預設保留下市股

`load_prices()` **含已下市公司**。這是刻意的 —— 我們研究的是下行風險,
而下市公司正是「下行風險實現」的極端樣本,排除掉會系統性低估風險。

要做存活者樣本的對照(**建議兩個都跑並在報告裡報差異**):

```python
alive = set(load_universe().query("is_listed_now")["code"])
px_survivor = px[px["code"].isin(alive)]
```

---

## 改完要跑的

```bash
pytest                    # 單元測試
twdata build              # 規格驗證會在這裡擋下不合格的表
twdata doctor             # 資料品質檢查
```

### 🔴 推之前先在「沒有資料的環境」再跑一次測試

CI 是在一台**全新、沒有任何資料**的機器上跑的。你本機有 `data/`,
所以某些測試可能**偷偷依賴了你本機的資料**而你不知道 —— 本機過、CI 掛。

把資料夾指到一個空目錄就能在本機重現 CI:

```powershell
# Windows
$env:TWDATA_HOME = "$env:TEMP\twdata_empty"; pytest; Remove-Item Env:TWDATA_HOME
```
```bash
# macOS / Linux
TWDATA_HOME=$(mktemp -d) pytest
```

兩種都要過(需要資料的測試會自動 skip,那是正常的)。

> 真實案例:ETF 排除規則有一段「名冊載不到就提早 return」,而那個 return
> 剛好在 `00` 規則前面。本機有名冊所以測試過了,CI 的乾淨機器上 `00` 規則根本沒執行。
> 更糟的是這不只是測試問題 —— 組員先跑 `fetch-finmind` 再跑 `universe` 的話,
> ETF 會被安靜地抓進來。

`doctor` 的 **WARN 不是錯誤**,是「你應該知道的限制」。讀訊息再決定要不要處理。
**FAIL 才是必須修的。** CI 也會跑 pytest 與規格一致性檢查。

---

## Git

* 直接推 `main` 就好(三個人的小專案,不需要 PR 流程),但**推之前先 `pytest`**。
* commit 訊息寫**為什麼**,不是寫「修改檔案」。
  好例子:`fix: 下市偵測誤把 ETF 當成下市股 —— 名冊只存普通股但價格層濾四位數代號`
* **不要 commit `data/`**(已 gitignore)、**不要 commit token**。
* 動到 `schema.py` 記得跑 `twdata schema`。

---

## 遇到怪數字時

先讀 [`docs/DATA_HAZARDS.md`](docs/DATA_HAZARDS.md)。裡面十二條坑有很大機率已經涵蓋你看到的現象。

如果 `doctor` 一次噴出成千上萬個問題:**先懷疑檢查寫錯了,不要馬上相信資料壞了**。
欄名對錯、型別不合、索引沒對齊,都會讓稽核工具產生大量假象。
稽核工具本身也要被稽核。
