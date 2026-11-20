# 期末簡報 v6_225 修改清單

- 檔案：`group_A_team_03_final_report_v6_225.pptx`（50 頁）
- 檢查日期：2026-11-20
- 對照版本：GitHub `main`（c38b1dd，已含 PR #32）
- 檢查方式：
  - 簡報上的數字逐一對照 repo 文件：`docs/REPORT_KIT.md`、`LABELS.md`、`LABEL_SENSITIVITY.md`、`DATA_LAYER.md`、`FINAL_TEST.md`、`MARKET_CHECK.md`、`KR_SOTA_COMPARISON.md`、`KR_CHUNG_COMPARISON.md`、`SETTINGS_CHECK.md`、`DYNAMICS_CHECK.md`。
  - 每張圖都跟旁邊的表格核對過。
  - 表格裡的 F1、MCC、比例、差距都重算過。

**總結**：數字大致正確，有三件事要處理：

1. 6 項一定要改（第一節）。
2. 第 29 頁的環境請 Brian 補（第二節）。
3. `presentation225` 的程式和結果檔請推上 GitHub（第三節）。

---

## 一、一定要改

### 1. 第 17、25、27 頁：資料來源的寫法

- **現在**：只寫 TWSE／TPEx，第 27 頁寫「Public official data」。但第 16 頁寫的是「FinMind API」，第 17 頁放的圖又是 FinMind 首頁截圖，前後不一致。
- **正確**：
  - 個股日資料主要從 FinMind 取得。FinMind 是開源 API，資料彙整自證交所和櫃買中心的公開資料。
  - 另外直接從證交所、櫃買抓四種資料，用來補缺和交叉比對：每日收盤行情、除權除息計算結果表、處置公告、國際證券辨識號碼（ISIN）名冊。
- **依據**：`docs/DATA_LAYER.md` 的「正式文件可以這樣寫」那一段。
- **注意**：那一段寫的「FinMind v2.0.10、擷取日期 2026-09-22」是舊資料包（2019 年起）的。十年資料包（`e0d7b104ee98`）是 2026-11-17 擷取的，資料到 2026-11-16。引用時要改成新的；套件版本見第二節 Danny 那一欄。

### 2. 第 45 頁：Chung & Kim 的 0.791

- **現在**：寫「Volatility-only 0.791 refers to COVID validation」，備忘稿也寫「validation-only」。
- **正確**（`docs/KR_CHUNG_COMPARISON.md`）：
  - 0.791 ± 0.060 是只用「過去 60 日報酬標準差」一個特徵排序，在 10 個**測試季末**（2019-12-30～2024-06-28）的 AUC 平均。它不是 COVID 驗證期的數字。
  - 同樣這 10 折，我們用 56 個技術指標的 LightGBM 是 0.769 ± 0.064。
- 如果 `presentation225` 另外重算過、真的是驗證期的數字，請附來源檔；沒有的話就照 repo 改。

### 3. 第 6 頁：標籤敏感度的期間

- **現在**：「Sensitivity to threshold and window: 2019–2023 only」。
- **正確**：換成十年資料包後，敏感度分析用的是開發期 2016–2023（驗證 2021、2022、2023 三年）。第 12 頁也是這樣寫的（`docs/LABEL_SENSITIVITY.md`）。
- 上一行「Fixed on 2019–2023 data only」是對的，不用改：標籤參數當初只用 2019–2023 決定（`docs/LABELS.md`）。

### 4. 第 27 頁備忘稿：還是舊資料包的數字

- **現在**：事件 27,051 個、來自 1,908 檔，反轉比延續 52 比 48。
- **正確**：事件 33,999 個、來自 1,960 檔。反轉比例全部是 53.7%，開發期 2016–2023 是 53.6%（`docs/REPORT_KIT.md`）。

### 5. 第 16 頁備忘稿：期中報告留下來的內容

- 備忘稿講的是 F2～F5，但投影片現在是 D2～D5。
- 備忘稿還說「事件標記、特徵工程、模型訓練和評估是接下來的工作」，這些現在都做完了。
- 請重寫或刪掉。

### 6. 草稿註記要刪

- 第 18 頁備忘稿最後一句：「Caveat: the ZIP contains docs and figures only, not full src/ or notebooks/, so the implementation has not been verified line by line.」
- 第 49 頁投影片上和備忘稿裡的「responsibilities to be confirmed by team members」：確認分工後刪掉。

---

## 二、第 29 頁：環境（請 Brian 補）

### 問題

表上目前的版本對不上我們查得到的兩套環境。表上寫的是：

- Python 3.11.9
- pandas 2.3.3／NumPy 2.4.6
- LightGBM 4.6／XGB 3.1／CatBoost 1.2
- 每次訓練 2 個執行緒

我們查得到的兩套環境：

- **Danny 那台**（建資料包、跑 repo 裡的檢查）：Python 3.13.15、LightGBM 4.7.0，細節見下表。
- **PR #29 的 `notebooks/brian/sota_review/requirements.txt`**：
  - Python 3.12、pandas 3.0.1、NumPy 2.3.5
  - LightGBM 4.7.0、XGBoost 3.4.1、scikit-learn 1.9.1
  - 程式裡寫 `n_jobs=4`

簡報大部分的結果來自 `notebooks/brian/sota_review/presentation225/`，這個資料夾 GitHub 上沒有，所以只有實際跑的人能提供正確的版本。

### 還缺的項目

- CPU、記憶體、OS 版本
- scikit-learn 版本（邏輯迴歸、隨機森林會用到）
- SHAP 是怎麼算的：用 LightGBM 內建的 `pred_contrib`，還是 shap 套件？版本是多少？
- Matplotlib 版本

### 「Reproducibility: Source 7ccd418」不完整

7ccd418 裡只有 225 個特徵的程式（PR #32），沒有產生 presentation225 結果的程式。把程式推上 GitHub 之後，這一行要改成那個 commit。

### 建議表格分兩欄

| 項目 | 資料與開發期檢查（Danny） | 簡報結果 presentation225（Brian） |
|---|---|---|
| 作業系統 | Windows 11 Home 25H2（build 26200） | 待補 |
| CPU | Intel Core Ultra 7 270K Plus（24 核） | 待補 |
| 記憶體 | 96 GB | 待補 |
| GPU | 沒用（全部用 CPU） | 待補 |
| Python | 3.13.15 | 待補 |
| 資料處理 | pandas 2.3.3、NumPy 2.5.4、PyArrow 26.0.0、SciPy 1.18.1 | 待補 |
| 模型 | LightGBM 4.7.0、XGBoost 3.4.1、CatBoost 1.2.10、scikit-learn 1.9.1 | 待補 |
| SHAP | — | 待補（用哪個套件、版本） |
| 畫圖 | Matplotlib 3.11.2 | 待補 |
| 抓資料 | FinMind 2.0.12 | — |
| 執行緒 | LightGBM 預設（全部核心） | 待補（目前寫每次 2 個） |
| 固定種子 | 0、1、2 | 0、1、2 |
| 程式／資料 | `main` c38b1dd（含 7ccd418）／資料包 `e0d7b104ee98` | presentation225 推上去的 commit／`e0d7b104ee98` |
| 自動測試 | GitHub Actions，Python 3.11 和 3.13 | — |

Danny 那台跑出來的 225 個特徵開發期 AUROC，跟簡報上的數字一致，只差在四捨五入（`docs/DYNAMICS_CHECK.md`）。所以環境不同，開發期的結果沒有變。

### Brian 要執行的指令

在跑 presentation225 的那個環境裡執行（先啟動那個虛擬環境），把輸出貼回來：

```powershell
python --version; python -m pip list --format=freeze | Select-String -Pattern "^(pandas|numpy|scikit-learn|lightgbm|xgboost|catboost|shap|matplotlib|scipy|pyarrow)=="; Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores; "{0:N0} GB" -f ((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB); (Get-CimInstance Win32_OperatingSystem).Caption
```

另外請補上每次訓練用幾個執行緒，以及 SHAP 是用哪個函式算的。

---

## 三、請 Brian 把 presentation225 推上 GitHub

- 很多頁的備忘稿在 Sources 引用 `notebooks/brian/sota_review/presentation225/` 底下的檔案，例如 `protocol.json`、`model_metrics.csv`、`comparison_intervals.csv`、`shap_*.csv`。但 `main` 和所有分支都沒有這個資料夾，別人查不到，也重現不了。
- 請把程式和結果檔一起推上去（開 PR），第 29 頁的 Reproducibility 才成立。
- 也請附上第 38 頁 2019／2020 補驗證 0.561／0.649 的出處。repo 裡 66 個特徵的版本是 0.562／0.620（`docs/SETTINGS_CHECK.md`），225 個在 2020 年高了 0.029，報告前最好確認一下。

---

## 四、可改可不改

- **「2026 (Jan–Oct)」**：2026 年的事件只到 10/15（預測日），寫「Jan–mid-Oct」比較準確。出現在第 21、25、26、31、34 頁。
- **第 44 頁的圖**：x 軸最右邊的「Equal-year mean」被切掉，只剩「mear」。
- **第 18 頁**：外部資料表是中文截圖，其他頁都是英文。
- **第 10 頁「dividend-adjusted close」**：還原不只有股利，也包含減資和面額變更（第 18 頁有寫），可以改成「adjusted close」。
- **小錯字**：
  - 第 25 頁「US indices ,VIX」，逗號前多一個空格。
  - 第 28 頁備忘稿「commit7ccd418」，少一個空格。

---

## 五、核對過、正確的

### 資料集（第 7、17、25、26、27 頁）

以下都跟 `docs/REPORT_KIT.md` 一致：

- 期間 2016-01-04～2026-11-16，共 2,647 個交易日
- 2,128 檔股票（含 141 檔已下市），4,603,965 筆個股日資料
- 33,999 個事件、來自 1,960 檔，最晚的預測日是 2026-10-15
- 開發期 21,498 個事件（反轉 53.6%），測試期 12,501 個事件（反轉 54.0%）
- 每年的事件數和反轉比例，加總是 33,999
- 37% 的事件，跟同一檔股票的前一個事件相隔不到 20 個交易日
- 13 個外部序列

### 定義、設定、特徵數

- **定義**（第 10、11 頁）：事件規則、標籤規則，以及三種結果的比例 36.7%／37.8%／25.5%（`docs/LABELS.md`、`REPORT_KIT.md`）。
- **模型設定**（第 21 頁）：超參數、四輪時間切分。第 29 頁備忘稿的 239 也對：開發期 21,498 減去最終訓練 21,259。
- **特徵數**（第 13、19 頁）：
  - 原本的 66 個 = 71 − 15 + 10（技術指標 71 個去掉重複的 15 個，再加融資融券 10 個）
  - 個股方向和加速度 132 個
  - 大盤 27 個 = 9 + 18
  - 合計 225 個

### 數字

- **基準線**（第 28 頁）：0.500／0.499／0.496／0.510。
- **跌幅規則的測試期**（第 31 頁）：0.533／0.525／0.521／0.527（`docs/FINAL_TEST.md`）。
- **66 個特徵**：開發期 0.574、測試期 0.564（第 20 頁）。
- **225 個特徵的開發期**：跟 PR #32 的結果一致，只差在四捨五入。
- **外部資料波動表**（第 44 頁）：−15.1、−3.2、−13.6、−7.2 和各自的區間（`docs/MARKET_CHECK.md`）。
- **韓國**（第 45 頁）：
  - Kang & Kim：我們 0.6713，論文 0.6249。
  - Chung & Kim：我們 0.769。

### 圖和表格

- 第 10、11、25、45 頁是 repo 最新版的圖；其他圖跟旁邊表格的數字一致。
- 表格內的算術也對得起來：
  - 第 32 頁：F1、平衡正確率、MCC、預測反轉的比例
  - 第 34 頁：1,563 ÷ 2,501 = 62.5%
  - 第 35 頁：各組之間的差距
  - 第 39 頁：長條長度跟數值成比例

### SHAP 的方向（第 41、42 頁）

- `w_high_gap_52` = 收盤 ÷ 52 週最高 − 1，數值越大代表越接近高點。所以「越接近高點、分數越低」這個解讀是對的。
- beeswarm、相依圖跟表格的方向一致。

---

## 六、只能查前後一致、沒辦法對到來源的

下面這些都出自 presentation225（GitHub 上沒有）。數字前後一致，也跟圖一致，但沒有來源檔可以核對：

- 測試期的 225 個特徵結果（第 31～36、47 頁）
- 模型比較（第 36 頁）
- 特徵族群拆解（第 20、37 頁）
- SHAP（第 39～43 頁）
- 225 個特徵版的標籤敏感度（第 12 頁）
- 校準（第 33 頁）
- 分類指標（第 32 頁）
- 2019／2020 補驗證（第 38 頁，見第三節）
