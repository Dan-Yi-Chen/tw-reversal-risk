# 新手上路：從零到拿到資料

給第一次接觸這個專案的組員。照著做就好，**每一步都有「該看到什麼」**，
看到的東西跟寫的不一樣就代表這步沒成功，不要往下走。

大部分組員只需要 **10 分鐘**（匯入別人抓好的資料）。只有負責抓資料的那一位需要掛著跑幾小時。

---

## 懶人包：一行跑完

先看你是哪一種:

### 組員(大部分人是這個)—— 10 分鐘

資料已經有人抓好了,你**不用自己抓**。跟負責資料的組員拿資料包(群組的雲端資料夾,
現在那份是 `twdata_tidy_2016-01-04_2026-11-16_e0d7b104ee98.zip`,2016-01 起,含外部市場資料),下載後在專案資料夾開終端機貼:

**Windows**
```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 -Import C:\Users\你\Downloads\twdata_tidy_2016-01-04_2026-11-16_e0d7b104ee98.zip
```

**Mac / Linux**
```bash
IMPORT=~/Downloads/twdata_tidy_2016-01-04_2026-11-16_e0d7b104ee98.zip bash run.sh
```

> 小提醒:路徑不會打?把 zip 檔**直接拖進終端機視窗**,路徑會自動貼上。

> **已經匯入過舊資料包(指紋 `9a226b0775d6`、`cf229ef3fdfb`,或 11-17 晚上短暫放過的 `d7507e576c2a`)的人**:先 `git pull`,再用上面同一行指令匯入新的資料包。
> 新版從 2016 年開始、多了外部市場資料(見 [`MARKET_DATA.md`](MARKET_DATA.md)),也修了幾個資料和標籤的問題,
> 事件和標籤數字會改變(舊資料會自動搬到 `data/tidy_backup_<時間>/`)。

跑完最後會印出一行**指紋**,這份資料包應該是 **`e0d7b104ee98`**。
**把它貼到群組,跟其他人的比對 —— 一樣才代表你們用的是同一份資料。**
不需要申請 FinMind token。

> 之後重新打包的資料包,檔名會多帶一段指紋(`twdata_tidy_起始日_結束日_指紋.zip`),
> 匯入後印出的指紋要跟檔名最後那串一樣。

匯入失敗的話,**照訊息做就好,不需要把專案刪掉重來** —— 匯入是先在暫存資料夾核對,
通過才換掉 `data/tidy/`,失敗時原本的資料不會被動到。最常見的是「程式版本比打包的人舊」:
先 `git pull` 再匯入一次。只有訊息說 zip 不完整或損壞時,才需要重新下載。

### 負責抓資料的人 —— 幾小時(掛著跑)

**Windows**
```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

**Mac / Linux**
```bash
bash run.sh
```

跑完後打包分享給組員:

```bash
twdata package        # 會在 repo 的上一層資料夾產生 twdata_tidy_起始日_結束日_指紋.zip
```

把那個 zip 丟到群組的雲端資料夾(2016 年起約 140 MB)。

### 韓股資料(跟 SOTA 論文比較用)—— 5 分鐘

另外一份資料包 `krdata_tidy_2000-01-04_2026-09-11_993a8af415bf.zip`,放在 `data/kr/`,跟台股分開。
做法(三行指令)、資料有哪些坑,都在 [`docs/KR_DATA.md`](KR_DATA.md)。

---

兩種腳本都會自動做完下面第 1~7 步(建環境、安裝、測試、取得資料、檢查),
中途卡住會告訴你要做什麼。**可以重複執行** —— 中斷了再跑一次就好。

看不懂它在做什麼、或想自己一步步來,就往下看。

---

## 第 0 步：你需要什麼

- **Python 3.11 或以上**。在終端機打 `python --version` 確認。
  沒有的話去 [python.org](https://www.python.org/downloads/) 裝，
  安裝時**記得勾「Add Python to PATH」**。
- **Git**。打 `git --version` 確認。
- 硬碟空間 **約 2 GB**。

> 「終端機」在 Windows 就是 **PowerShell**（開始選單搜尋 PowerShell）。
> Mac 就是「終端機 / Terminal」。

---

## 第 1 步：把專案抓下來

```bash
git clone https://github.com/Dan-Yi-Chen/tw-reversal-risk.git
cd tw-reversal-risk
```

**該看到**：多了一個 `tw-reversal-risk` 資料夾，裡面有 `README.md`、`src`、`tests`。

---

## 第 2 步：建立獨立的 Python 環境

這一步是把這個專案用到的套件裝在自己的小房間裡，不會污染你電腦上其他的 Python。

**Windows：**
```powershell
python -m venv .venv
.venv\Scripts\activate
```

**Mac / Linux：**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**該看到**：命令提示字元最前面多出 `(.venv)`。
沒有的話就是沒啟動成功，後面會裝到錯的地方。

> 小提醒:**每次重開終端機都要再跑一次 `activate`。**
> 忘記的話會出現「找不到 twdata」之類的錯誤，那不是壞掉，只是沒進房間。

---

## 第 3 步：安裝

```bash
pip install -e ".[dev]"
```

**該看到**：最後一行類似 `Successfully installed twdata-0.1.0 ...`。

驗證一下：

```bash
pytest
```

**該看到**：`33 passed`（數字可能更多）。有 failed 就先在群組問，不要繼續。

---

## 第 4 步：申請 FinMind token（5 分鐘，但很值得）

我們的股價資料主要來自 FinMind。不辦帳號也能用，但**每小時只能抓 300 次**，
辦了免費帳號變成 **600 次**，抓資料的時間直接減半。

1. 去 [finmindtrade.com](https://finmindtrade.com) 註冊（免費）
2. 登入後在帳號頁面找到 **API Token**，複製它
3. 在終端機設定（**這行只要做一次，電腦會記住**）：

**Windows：**
```powershell
setx FINMIND_TOKEN "貼上你的token"
```

**Mac / Linux：**
```bash
echo 'export FINMIND_TOKEN="貼上你的token"' >> ~/.zshrc   # bash 的話改成 ~/.bashrc
```

4. **關掉終端機再重新打開**（不重開的話設定不會生效，這是最常見的卡關點）
5. 重開之後記得再 `cd tw-reversal-risk` 並 `activate` 一次

**確認有沒有成功**（只會印長度，不會印出你的 token）：

**Windows：**
```powershell
[Environment]::GetEnvironmentVariable('FINMIND_TOKEN','User').Length
```
**該看到**：一個兩百多的數字。印出空白就是沒設成功。

> **注意:token 不要貼進程式碼、不要 commit、不要傳到群組。** 它等於你的帳號密碼。

---

## 第 5 步：抓資料（掛著跑，不用顧）

```bash
twdata all --from 2021-09-01 --wait-quota
```

這一行會自動做完全部：抓名冊 → 抓每日行情 → 抓除權息 → 抓處置股 → 抓融資融券
→ 整理成表格 → 跑資料品質檢查。

**要跑幾個小時**，建議**睡前開著讓它跑**。

**該看到**：一直有進度訊息在跑，例如

```
[抓取] 2021-09-01 → 2026-09-15(逐交易日全市場快照)
  …2021-10-01 · 已抓 42 個(市場×日) · 跳過 0 · 非交易日 3 · 失敗 0
```

### 中途會發生、但都是正常的事

| 你看到 | 意思 | 要做什麼 |
|---|---|---|
| `⏳ 撞到額度上限,等 61 分鐘後自動續抓` | FinMind 一小時的額度用完了 | **什麼都不用做**，它會自己等 |
| `非交易日 38` | 假日、颱風假 | 正常，那些天本來就沒資料 |
| 不小心關掉終端機 / 電腦重開 | — | **重跑同一行指令就好**，抓過的會自動跳過，不會重抓 |
| `失敗 3` 之類的少數失敗 | 網路不穩 | 跑完再跑一次同一行，它會補 |

> **注意:不要為了加快而改程式裡的等待時間。** 那些間隔是為了不要被證交所擋。
> 被擋的話是三個人一起沒資料。

---

## 第 6 步：確認資料是好的

```bash
twdata doctor
```

**該看到**最後一行類似：

```
FAIL 0 · WARN 0 · OK 13
```

**判讀方式：**

- **`FAIL 0`** ← 只要這個是 0 就沒問題，可以開始用了
- **`WARN`** 不是錯誤，是「你應該知道的限制」。
  正常的資料包應該是 0；出現的話代表有新的狀況要查（例如某天的除權息表沒抓到），
  **每一條 WARN 的訊息都寫了它是什麼意思**，讀一下，有疑問貼到群組。
- **`FAIL` 不是 0** ← 把整段訊息貼到群組，不要自己猜。

---

## 第 7 步：開始用資料

在 Python（或 Jupyter）裡：

```python
from twdata import load_prices, load_universe, load_margin

# 還原後的股價（除權息、減資、股票分割都處理好了）。專題一律讀全部，不要加起始日
px = load_prices(adjust=True)

# 想要一起帶融資融券
px = load_prices(adjust=True, with_margin=True)

# 只要特定幾檔
px = load_prices(codes=["2330", "2317"], adjust=True)

# 名冊（含上市日、創新板標記、是否已下市）
uni = load_universe()
```

拿到的表格長這樣（每一列是「某一天的某一檔股票」）：

| date | code | close | adj_close | volume_shares | margin_util | disp_announced |
|---|---|---|---|---|---|---|
| 2026-09-15 | 2330 | 2385.0 | 2385.0 | 15215752 | 0.03 | False |

### 三件一定要知道的事

**一、不要自己去讀 `data/` 裡的檔案。**
一律用 `load_prices()`。直接讀檔拿到的是**沒有還原除權息**的價格，
算出來的報酬率在配息日會憑空少一截。

**二、算報酬率要用 `adj_close` 不是 `close`。**
`close` 是當天實際的市價（對得上看盤軟體），
`adj_close` 是還原除權息後的價格（才能跨時間比較）。

**三、資料裡**包含**已經下市的公司，這是故意的。**
我們研究的是「下跌風險」，而下市的公司多半就是跌到下市的——
把它們拿掉，資料會看起來比真實世界溫和很多，結論就不可信了。

要做「只留活著的公司」的對照組（**建議兩種都跑，在報告裡比較差異**）：

```python
alive = set(load_universe().query("is_listed_now")["code"])
px_survivor = px[px["code"].isin(alive)]
```

---

## 常見問題

**Q：`twdata: command not found` / 找不到 twdata**
A：忘記 `activate` 了。回到專案資料夾跑一次 activate（第 2 步）。

**Q：中途關掉了，資料會不會壞？**
A：不會。抓到的每個檔案都是完整寫入才存檔的。重跑同一行指令會從斷點繼續。

**Q：`data/` 資料夾好大，可以刪嗎？**
A：`data/tidy/` 可以刪，跑 `twdata build` 會重生（幾分鐘；匯入資料的組員沒有 raw，要重新匯入）。
**`data/raw/` 不要刪**，那個要重抓好幾小時。
`data/tidy_backup_<時間>/` 是匯入時留下的舊資料（見下面），確認新資料沒問題就可以刪。

**Q：匯入失敗 / 指紋對不上？**
A：照錯誤訊息做，**不需要把專案刪掉重來**。匯入是先解到暫存資料夾核對，通過才換掉 `data/tidy/`，
失敗時原本的資料不會被動到。訊息會逐表列出哪裡不一樣，並講是哪一種情況：
- 「程式版本比打包的人舊」→ 先 `git pull` 再匯入一次（重新下載沒有用）
- 「zip 本身不完整或損壞」→ 重新下載，下載完確認檔案大小跟雲端上的一樣
- 其他 → 把整段訊息貼到群組

**Q：`data/` 底下多了 `tidy_backup_<時間>` 資料夾？**
A：匯入時，原本的 `data/tidy/` 會整個搬到這裡（不刪），訊息裡會印出路徑。確認新資料沒問題就可以整個刪掉。
自己的檔案不要存在 `data/tidy/` 裡 —— 每次匯入都會跟著舊資料搬走。

**Q：run.ps1 叫我先關掉 VS Code 或 Jupyter？**
A：VS Code 或 Jupyter 開著同一個 `.venv` 時，Windows 會鎖住裡面的檔案，安裝只做一半就會壞掉
（VS Code 會跳「重新整理套件時發生錯誤」）。關掉再跑。用 `-Import` 匯入時，套件已經裝好就不會重裝。

**Q：我的資料跟組員的不一樣？**
A：跑 `twdata build` 讓大家的整理結果一致。如果還是不一樣，
比對一下 `twdata doctor` 的「覆蓋率」那行（交易日數、檔數）。
抓的日期範圍不同就會不一樣。

**Q：可以三個人共用一份資料嗎？**
A：可以。把資料放共用磁碟，然後每個人設 `TWDATA_HOME` 指到同一個位置。
但**不要兩個人同時跑 `twdata all`**，會互相蓋掉。

---

## 接下來

- 想知道專案做到哪、自己下一步做什麼 → [`NEXT_STEPS.md`](NEXT_STEPS.md)
- 想知道資料有哪些坑 → [`DATA_HAZARDS.md`](DATA_HAZARDS.md)（**開始分析前建議讀一次**）
- 想知道每個欄位的意思 → [`SCHEMA.md`](SCHEMA.md)
- 想改程式或加新的資料來源 → [`../CONTRIBUTING.md`](../CONTRIBUTING.md)
